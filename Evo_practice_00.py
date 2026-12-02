"""
predator_prey_evo.py  -  first toy model: rabbits vs wolves over 1000 generations.

Every individual carries heritable traits (0..1 scale). Each generation:
  1. Wolves hunt rabbits (finding prey, chase, kill; wolves compete for the same kills)
  2. Droughts / grass supply limit rabbit food (rabbits compete for grass)
  3. Survivors reproduce; children inherit parent traits + a tiny random mutation

Nothing is scripted: any trend you see comes from the trade-offs below.

Run:   python predator_prey_evo.py
       python predator_prey_evo.py --gens 1000 --seed 7 --mut 0.03
Needs: pip install numpy matplotlib
"""
import argparse, csv, json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

R_TRAITS = ["size", "speed", "agility", "vigilance"]
W_TRAITS = ["size", "bite", "snout", "stamina"]
LO, HI = 0.02, 1.0

P = dict(
    generations=1000, seed=1,
    rabbit_start=2000, wolf_start=60, start_sd=0.05, mut_sd=0.03,
    grass_rabbits=2500,          # grass supply = food needed by this many average rabbits
    max_rabbits=6000, max_wolves=600,          # safety caps
    hunt_attempts=8,          # hunting attempts per wolf per generation
    search_half=400,             # prey density at which a wolf finds prey 50% of the time
    wolf_crowding=300,           # wolves get in each other's way as their number rises
    rabbit_fecundity=3.0, wolf_fecundity=2.0,
    rescue_rabbits=50, rescue_wolves=8,        # immigrants if a species nearly dies out
)


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


# ---------- costs (energy needed per generation) ----------
def rabbit_need(r):
    s, sp, ag, vi = r.T
    return 0.5 * (0.5 + s) ** 0.75 + 0.8 * sp ** 2 + 0.6 * ag ** 2 + 0.15 * vi


def wolf_need(w):
    s, b, sn, st = w.T
    return (0.5 + s) ** 0.75 + 0.4 * b ** 2 + 0.3 * st ** 2 + 0.1 * sn


# ---------- environment: slow climate cycle + random droughts ----------
def make_env(G, rng):
    t = np.arange(G)
    env = 1 + 0.2 * np.sin(2 * np.pi * t / 200) + rng.normal(0, 0.05, G)
    drought = np.zeros(G, bool)
    g = 0
    while g < G:
        if rng.random() < 0.01:
            L = int(rng.integers(5, 15))
            drought[g:g + L] = True
            g += L
        else:
            g += 1
    env[drought] *= 0.55
    return env, drought


# ---------- hunting ----------
def hunt(W, R, rng, P):
    nW, nR = len(W), len(R)
    A = P["hunt_attempts"]
    wi = np.repeat(np.arange(nW), A)
    found = rng.random(wi.size) < nR / (nR + P["search_half"])      # food challenge: scarce prey is hard to find
    wi = wi[found]
    ri = rng.integers(0, nR, wi.size)
    w, r = W[wi], R[ri]

    spotted = rng.random(wi.size) < 0.5 * r[:, 3]                    # vigilant rabbits spot the wolf early
    pursuit = 0.45 * w[:, 3] + 0.2 * (1 - w[:, 0]) + 0.15           # stamina helps, heavy wolves are a bit slower
    escape = 0.5 * r[:, 1] + 0.35 * r[:, 2] + 0.15 * (1 - r[:, 0])   # speed, agility, small body
    crowd = 1.0 / (1.0 + nW / P["wolf_crowding"])                    # competition: interference between wolves
    p_catch = sigmoid(7 * (pursuit + 0.25 * w[:, 2] - escape)) * crowd   # long snout = more reach
    bite_force = w[:, 1] * (1.2 - 0.6 * w[:, 2]) * (0.6 + 0.8 * w[:, 0])  # long snout = weaker bite
    toughness = 0.15 + 0.4 * r[:, 0]
    p_kill = sigmoid(6 * (bite_force - toughness))

    ok = (~spotted) & (rng.random(wi.size) < p_catch) & (rng.random(wi.size) < p_kill)
    s_idx = rng.permutation(np.flatnonzero(ok))
    uniq_r, first = np.unique(ri[s_idx], return_index=True)          # one rabbit can only feed one wolf
    winners = s_idx[first]
    meat = 0.5 + 0.8 * R[uniq_r, 0]
    intake = np.bincount(wi[winners], weights=meat, minlength=nW)
    stats = dict(kills=len(uniq_r), stolen=len(s_idx) - len(winners), attempts=nW * A)
    return uniq_r, intake, stats


def reproduce(pop, counts, rng, mut, cap):
    k = pop.shape[1]
    parents = np.repeat(np.arange(len(pop)), counts)
    if len(parents) > cap:
        parents = rng.choice(parents, cap, replace=False)
    kids = pop[parents] + rng.normal(0, mut, (len(parents), k))
    return np.clip(kids, LO, HI)


def run(P):
    rng = np.random.default_rng(P["seed"])
    G = P["generations"]
    env, drought = make_env(G, rng)
    R = np.clip(rng.normal(0.5, P["start_sd"], (P["rabbit_start"], 4)), LO, HI)
    W = np.clip(rng.normal(0.5, P["start_sd"], (P["wolf_start"], 4)), LO, HI)
    supply0 = P["grass_rabbits"] * 0.925      # 0.925 = need of an average starting rabbit (all traits 0.5)

    H = {k: [] for k in ["n_rabbit", "n_wolf", "env", "drought", "kills_per_wolf", "pred_mortality",
                         "hit_rate", "stolen_frac", "wolf_ratio", "wolf_hungry", "rabbit_share",
                         "rescued_rabbit", "rescued_wolf"]}
    for t in R_TRAITS:
        H["r_" + t], H["r_" + t + "_sd"] = [], []
    for t in W_TRAITS:
        H["w_" + t], H["w_" + t + "_sd"] = [], []

    for g in range(G):
        nR, nW = len(R), len(W)
        for i, t in enumerate(R_TRAITS):
            H["r_" + t].append(R[:, i].mean()); H["r_" + t + "_sd"].append(R[:, i].std())
        for i, t in enumerate(W_TRAITS):
            H["w_" + t].append(W[:, i].mean()); H["w_" + t + "_sd"].append(W[:, i].std())

        killed, intake, st = hunt(W, R, rng, P)
        alive = np.ones(nR, bool); alive[killed] = False
        if drought[g]:                                    # drought: small rabbits die more
            dd = (rng.random(nR) < np.clip(0.25 * (1.2 - R[:, 0]), 0, 1)) & alive
            alive &= ~dd
        Rs = R[alive]

        need = rabbit_need(Rs)
        share = min(1.0, supply0 * env[g] / need.sum())   # competition for grass
        ratio_r = share * (1 - 0.25 * Rs[:, 3])           # vigilant rabbits graze less
        mean_r = P["rabbit_fecundity"] * np.clip(ratio_r - 0.2, 0, 1) * (0.6 + 0.8 * Rs[:, 0])
        newR = reproduce(Rs, rng.poisson(mean_r), rng, P["mut_sd"], P["max_rabbits"])

        ratio_w = intake / wolf_need(W)
        mean_w = P["wolf_fecundity"] * np.clip(ratio_w - 0.4, 0, 1.3)
        newW = reproduce(W, rng.poisson(mean_w), rng, P["mut_sd"], P["max_wolves"])

        resR = resW = 0
        if len(newR) < P["rescue_rabbits"]:               # keep the run alive; counted and plotted
            extra = np.clip(R.mean(0) + rng.normal(0, 0.03, (P["rescue_rabbits"], 4)), LO, HI)
            newR = np.vstack([newR, extra]); resR = 1
        if len(newW) < P["rescue_wolves"]:
            extra = np.clip(W.mean(0) + rng.normal(0, 0.03, (P["rescue_wolves"], 4)), LO, HI)
            newW = np.vstack([newW, extra]); resW = 1

        H["n_rabbit"].append(nR); H["n_wolf"].append(nW)
        H["env"].append(env[g]); H["drought"].append(bool(drought[g]))
        H["kills_per_wolf"].append(st["kills"] / nW)
        H["pred_mortality"].append(st["kills"] / nR)
        H["hit_rate"].append(st["kills"] / st["attempts"])
        H["stolen_frac"].append(st["stolen"] / max(1, st["kills"] + st["stolen"]))
        H["wolf_ratio"].append(ratio_w.mean()); H["wolf_hungry"].append((ratio_w < 0.6).mean())
        H["rabbit_share"].append(share)
        H["rescued_rabbit"].append(resR); H["rescued_wolf"].append(resW)
        R, W = newR, newW
    return {k: np.array(v) for k, v in H.items()}, R, W


def plot(H, W_final, P, path):
    g = np.arange(P["generations"])
    fig, ax = plt.subplots(3, 3, figsize=(18, 13))
    ax = ax.ravel()

    def shade(a):
        a.fill_between(g, 0, 1, where=H["drought"], transform=a.get_xaxis_transform(),
                       color="grey", alpha=0.18, lw=0)

    def traits(a, prefix, names, title):
        for t in names:
            m, s = H[prefix + t], H[prefix + t + "_sd"]
            a.plot(g, m, label=t); a.fill_between(g, m - s, m + s, alpha=0.12)
        a.set_title(title); a.set_xlabel("generation"); a.set_ylabel("trait value (0-1)")
        a.legend(ncol=2, fontsize=8); shade(a)

    a = ax[0]; shade(a)
    a.plot(g, H["n_rabbit"], color="tab:blue"); a.set_ylabel("rabbits", color="tab:blue")
    b = a.twinx(); b.plot(g, H["n_wolf"], color="tab:red"); b.set_ylabel("wolves", color="tab:red")
    a.set_title("1. Population sizes (grey = drought)"); a.set_xlabel("generation")
    for gg in np.flatnonzero(H["rescued_wolf"] | H["rescued_rabbit"]):
        a.axvline(gg, color="k", lw=0.5, alpha=0.4)

    traits(ax[1], "r_", R_TRAITS, "2. Rabbit traits (mean ± 1 sd)")
    traits(ax[2], "w_", W_TRAITS, "3. Wolf traits (mean ± 1 sd)")

    a = ax[3]; shade(a)
    a.plot(g, H["env"], label="grass supply multiplier", color="tab:green")
    a.plot(g, H["rabbit_share"], label="share of food need met (rabbits)", color="tab:olive")
    a.set_title("4. Food challenge for rabbits"); a.set_xlabel("generation"); a.legend(fontsize=8)

    a = ax[4]; shade(a)
    a.plot(g, H["kills_per_wolf"], color="tab:red", label="kills per wolf")
    a.set_xlabel("generation"); a.set_ylabel("kills per wolf", color="tab:red")
    b = a.twinx(); b.plot(g, H["pred_mortality"], color="tab:blue", alpha=0.7)
    b.set_ylabel("fraction of rabbits eaten", color="tab:blue"); a.set_title("5. Predation pressure")

    a = ax[5]; shade(a)
    a.plot(g, H["wolf_ratio"], label="wolf food intake / need", color="tab:red")
    a.plot(g, H["wolf_hungry"], label="fraction of wolves hungry", color="tab:orange")
    a.plot(g, H["stolen_frac"], label="kills lost to competing wolves", color="tab:purple")
    a.axhline(1, color="k", lw=0.5, ls=":")
    a.set_title("6. Wolf food and competition"); a.set_xlabel("generation"); a.legend(fontsize=8)

    a = ax[6]
    sc = a.scatter(H["n_rabbit"], H["n_wolf"], c=g, cmap="viridis", s=6)
    a.plot(H["n_rabbit"], H["n_wolf"], color="grey", lw=0.3)
    plt.colorbar(sc, ax=a, label="generation")
    a.set_xlabel("rabbits"); a.set_ylabel("wolves"); a.set_title("7. Predator-prey phase plot")

    a = ax[7]
    a.plot(g, np.mean([H["r_" + t + "_sd"] for t in R_TRAITS], axis=0), label="rabbits", color="tab:blue")
    a.plot(g, np.mean([H["w_" + t + "_sd"] for t in W_TRAITS], axis=0), label="wolves", color="tab:red")
    a.set_title("8. Genetic variation (mean trait sd)"); a.set_xlabel("generation"); a.legend()

    a = ax[8]
    sc = a.scatter(W_final[:, 2], W_final[:, 1], c=W_final[:, 0], cmap="plasma", s=14)
    plt.colorbar(sc, ax=a, label="wolf size")
    a.set_xlabel("snout length"); a.set_ylabel("bite effectiveness")
    a.set_title("9. Final wolves: bite vs snout trade-off")

    fig.suptitle(f"Rabbit-wolf coevolution, {P['generations']} generations, seed {P['seed']}, "
                 f"mutation sd {P['mut_sd']}", fontsize=15)
    fig.tight_layout(); fig.savefig(path, dpi=110); plt.close(fig)



if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--gens", type=int, default=P["generations"])
    ap.add_argument("--seed", type=int, default=P["seed"])
    ap.add_argument("--mut", type=float, default=P["mut_sd"])
    a = ap.parse_args()

    P.update(
        generations=a.gens,
        seed=a.seed,
        mut_sd=a.mut
    )

    # Create an output folder beside this Python file
    output_dir = Path(__file__).resolve().parent / "outputs"
    output_dir.mkdir(exist_ok=True)

    # Run the simulation
    H, R_final, W_final = run(P)

    # Generate and save all 9 graphs
    graph_path = output_dir / "predator_prey_result.png"
    plot(H, W_final, P, str(graph_path))

    # Save simulation history
    csv_path = output_dir / "predator_prey_history.csv"

    with open(csv_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["generation"] + list(H))

        for i in range(P["generations"]):
            w.writerow([i] + [H[k][i] for k in H])

    # Save simulation parameters
    json_path = output_dir / "predator_prey_params.json"

    with open(json_path, "w") as f:
        json.dump(P, f, indent=1)

    # Print simulation statistics
    print(
        f"rabbits: min {H['n_rabbit'].min()} "
        f"max {H['n_rabbit'].max()} "
        f"| wolves: min {H['n_wolf'].min()} "
        f"max {H['n_wolf'].max()}"
    )

    print(
        f"rescue events: rabbits {H['rescued_rabbit'].sum()}, "
        f"wolves {H['rescued_wolf'].sum()}"
    )

    for pre, names in (("r_", R_TRAITS), ("w_", W_TRAITS)):
        for t in names:
            s = H[pre + t][:50].mean()
            e = H[pre + t][-50:].mean()

            print(
                f"{'rabbit' if pre == 'r_' else 'wolf':6s} "
                f"{t:10s} first50 {s:.3f} -> last50 {e:.3f}"
            )

    # Show where the files were saved
    print("\n" + "=" * 50)
    print("SIMULATION FILES SAVED SUCCESSFULLY")
    print("=" * 50)
    print(f"Graphs:    {graph_path}")
    print(f"CSV data:  {csv_path}")
    print(f"Parameters:{json_path}")
    print("=" * 50)
