#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
CriticalFL (paper-style classic logic) + Contribution Selection v4 (diverse + annealed mix + alignment-weighted EMA)

This file is a CLEANED version:
- Removed ALL scheduler branching (classic/budgeted) and ALL budgeted scheduler code.
- Kept paper logic:
  (1) CPCheck-based CLP detection
  (2) m_t dynamic participant number
  (3) CPR compression behavior: keep_ratio=0.2 when CLP and compression enabled
- Kept v4 contribution selection:
  (4) Phase-annealed mix contrib/random selection
  (5) Diversity-aware greedy k-center (cosine distance) on gradient sketch / label hist
  (6) Alignment-weighted contribution update
  (7) Extra diagnostics + metrics.csv
  (8) Experiment arguments/config recording (json/yaml/txt)
"""

from Sims import *
from Settings import *

import argparse
import os
import numpy as np
import csv
import time
import json
from datetime import datetime

os.environ["CUDA_VISIBLE_DEVICES"] = "3"


# =========================
# Utilities: safe serialization
# =========================
def _json_safe(obj):
    """Make obj JSON-serializable as much as possible."""
    try:
        if isinstance(obj, (str, int, float, bool)) or obj is None:
            return obj
        if isinstance(obj, (list, tuple)):
            return [_json_safe(x) for x in obj]
        if isinstance(obj, dict):
            return {str(k): _json_safe(v) for k, v in obj.items()}
        if hasattr(obj, "tolist"):
            return obj.tolist()
        return str(obj)
    except Exception:
        return str(obj)


def _dump_txt(path, data: dict, title: str = ""):
    with open(path, "w", encoding="utf-8") as f:
        if title:
            f.write(title.strip() + "\n")
            f.write("=" * max(8, len(title.strip())) + "\n\n")
        for k in sorted(list(data.keys()), key=lambda x: str(x)):
            f.write(f"{k}: {data[k]}\n")


def _dump_json(path, data: dict):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(_json_safe(data), f, ensure_ascii=False, indent=2)


def _dump_yaml_or_fallback(path, data: dict):
    """
    Try yaml (PyYAML). If not available, fallback to txt with .yaml extension.
    """
    try:
        import yaml  # type: ignore
        with open(path, "w", encoding="utf-8") as f:
            yaml.safe_dump(_json_safe(data), f, allow_unicode=True, sort_keys=True)
    except Exception:
        _dump_txt(path, _json_safe(data), title="(YAML not available, fallback key-value dump)")


def record_experiment(log_dir: str, mode: str, args_dict: dict, configs_dict: dict, meta_dict: dict):
    """
    mode: 'json' | 'yaml' | 'txt'
    Writes:
      - run_args.*
      - run_configs.*
      - run_meta.*
    """
    os.makedirs(log_dir, exist_ok=True)
    mode = str(mode).lower().strip()
    if mode not in ["json", "yaml", "txt"]:
        mode = "json"

    if mode == "json":
        _dump_json(os.path.join(log_dir, "run_args.json"), args_dict)
        _dump_json(os.path.join(log_dir, "run_configs.json"), configs_dict)
        _dump_json(os.path.join(log_dir, "run_meta.json"), meta_dict)
    elif mode == "yaml":
        _dump_yaml_or_fallback(os.path.join(log_dir, "run_args.yaml"), args_dict)
        _dump_yaml_or_fallback(os.path.join(log_dir, "run_configs.yaml"), configs_dict)
        _dump_yaml_or_fallback(os.path.join(log_dir, "run_meta.yaml"), meta_dict)
    else:
        _dump_txt(os.path.join(log_dir, "run_args.txt"), _json_safe(args_dict), title="ARGS")
        _dump_txt(os.path.join(log_dir, "run_configs.txt"), _json_safe(configs_dict), title="CONFIGS")
        _dump_txt(os.path.join(log_dir, "run_meta.txt"), _json_safe(meta_dict), title="META")

    with open(os.path.join(log_dir, "record_mode.txt"), "w", encoding="utf-8") as f:
        f.write(f"record_mode: {mode}\n")


# =========================
# CSV Logger (append per round)
# =========================
class CSVLogger:
    def __init__(self, log_dir: str, filename: str, fieldnames):
        os.makedirs(log_dir, exist_ok=True)
        self.path = os.path.join(log_dir, filename)
        self.fieldnames = list(fieldnames)

        if not os.path.exists(self.path):
            with open(self.path, "w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=self.fieldnames)
                writer.writeheader()

    def log(self, row: dict):
        out = {k: row.get(k, "") for k in self.fieldnames}
        with open(self.path, "a", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=self.fieldnames)
            writer.writerow(out)


# =========================
# Contribution-based selector (v4)
# =========================
class ContributionSelectorV4:
    """
    Contribution-based client selection with diversity constraints (Non-IID friendly).

    - Maintains an EMA contribution score per client.
    - Optionally selects m clients using diversity-aware greedy k-center under cosine distance.
    """

    def __init__(
        self,
        n_clients: int,
        beta: float = 0.9,
        temp: float = 0.7,
        min_prob: float = 0.01,
        eps_uniform: float = 0.05,
        cooldown_gamma: float = 0.7,
        warmup_rounds: int = 5,
        # diversity knobs
        sketch_dim: int = 256,
        topk_mult: int = 5,
        score_lambda: float = 0.30,  # 0 -> pure diversity, 1 -> pure score
        seed: int = 0,
    ):
        self.n_clients = int(n_clients)
        self.beta = float(beta)
        self.temp = float(temp)
        self.min_prob = float(min_prob)
        self.eps_uniform = float(eps_uniform)
        self.cooldown_gamma = float(cooldown_gamma)
        self.warmup_rounds = int(warmup_rounds)

        self.sketch_dim = int(sketch_dim)
        self.topk_mult = int(topk_mult)
        self.score_lambda = float(score_lambda)

        self.rng = np.random.default_rng(int(seed))

        self.s = np.zeros(self.n_clients, dtype=np.float64)
        self.cooldown_w = np.ones(self.n_clients, dtype=np.float64)
        self.last_used = []

    def reset(self):
        self.s[:] = 0.0
        self.cooldown_w[:] = 1.0
        self.last_used = []

    def update_scores(self, contrib_dict: dict):
        if not contrib_dict:
            return
        for k, v in contrib_dict.items():
            i = int(k)
            if 0 <= i < self.n_clients:
                self.s[i] = self.beta * self.s[i] + (1.0 - self.beta) * float(v)

    def update_from_round(self, selected_ids, contrib_values, round_idx: int):
        try:
            if selected_ids is None or contrib_values is None:
                return
            d = {}
            for cid, v in zip(list(selected_ids), list(contrib_values)):
                d[int(cid)] = float(v)
            self.update_scores(d)
        except Exception:
            return

    @staticmethod
    def _safe_cos_dist(a: np.ndarray, b: np.ndarray) -> float:
        na = float(np.linalg.norm(a))
        nb = float(np.linalg.norm(b))
        if na <= 1e-12 or nb <= 1e-12:
            return 0.0
        sim = float(np.dot(a, b) / (na * nb))
        sim = max(min(sim, 1.0), -1.0)
        return 1.0 - sim

    def _greedy_kcenter(self, candidates: list, m: int, score: np.ndarray, feat_fn) -> list:
        if len(candidates) <= m:
            return list(candidates)

        K = min(len(candidates), max(m + 1, self.topk_mult * m))
        order = np.argsort(-score)
        pool_idx = order[:K]
        pool = [candidates[i] for i in pool_idx]
        pool_score = score[pool_idx]

        if self.eps_uniform > 0 and self.rng.random() < self.eps_uniform:
            seed_cid = int(self.rng.choice(pool))
        else:
            seed_cid = pool[int(np.argmax(pool_score))]

        chosen = [seed_cid]
        feats = {cid: feat_fn(cid) for cid in pool}
        chosen_feat = [feats[seed_cid]]

        while len(chosen) < m:
            best_cid = None
            best_obj = -1e18

            for cid, s_norm in zip(pool, pool_score):
                if cid in chosen:
                    continue
                v = feats[cid]
                dmin = 1e18
                for cf in chosen_feat:
                    dmin = min(dmin, self._safe_cos_dist(v, cf))
                obj = (1.0 - self.score_lambda) * dmin + self.score_lambda * float(s_norm)

                if obj > best_obj:
                    best_obj = obj
                    best_cid = cid

            if best_cid is None:
                break

            chosen.append(best_cid)
            chosen_feat.append(feats[best_cid])

        if len(chosen) < m:
            remain = [c for c in candidates if c not in chosen]
            if len(remain) > 0:
                extra = list(self.rng.choice(remain, size=min(m - len(chosen), len(remain)), replace=False))
                chosen.extend(extra)

        return chosen[:m]

    def sample(self, m: int, round_idx: int, feat_fn=None) -> list:
        m = int(m)
        m = max(1, min(m, self.n_clients))

        self.cooldown_w[:] = np.power(self.cooldown_w, self.cooldown_gamma)
        if len(self.last_used) > 0:
            self.cooldown_w[self.last_used] *= self.cooldown_gamma

        if round_idx <= self.warmup_rounds:
            chosen = list(self.rng.choice(self.n_clients, size=m, replace=False))
            self.last_used = chosen
            return chosen

        score = np.maximum(self.s, 0.0) * np.maximum(self.cooldown_w, 0.0)

        if float(np.max(score)) <= 1e-12:
            chosen = list(self.rng.choice(self.n_clients, size=m, replace=False))
            self.last_used = chosen
            return chosen

        score_norm = (score - float(score.min())) / (float(score.max() - score.min()) + 1e-12)
        candidates = list(range(self.n_clients))

        if feat_fn is not None:
            chosen = self._greedy_kcenter(candidates=candidates, m=m, score=score_norm, feat_fn=feat_fn)
            self.last_used = chosen
            return chosen

        temp = max(self.temp, 1e-6)
        z = score / temp
        z = z - np.max(z)
        probs = np.exp(z)
        probs = probs / (np.sum(probs) + 1e-12)
        probs = (1.0 - self.eps_uniform) * probs + self.eps_uniform * (np.ones_like(probs) / len(probs))
        probs = np.maximum(probs, self.min_prob / self.n_clients)
        probs = probs / np.sum(probs)

        chosen = list(self.rng.choice(self.n_clients, size=m, replace=False, p=probs))
        self.last_used = chosen
        return chosen

    def select(self, m: int, round_idx: int, feat_fn=None):
        return self.sample(m=m, round_idx=round_idx, feat_fn=feat_fn)


# =========================
# Main FL procedure
# =========================
class FL_Proc:
    def __init__(self, configs):
        self.DataName = configs["dname"]
        self.ModelName = configs["mname"]
        self.NClients = configs["nclients"]
        self.PClients = configs["pclients"]
        self.IsIID = configs["isIID"]
        self.Alpha = configs["alpha"]
        self.Aug = configs["aug"]
        self.MaxIter = configs["iters"]
        self.LR = configs["learning_rate"]
        self.Normal = configs["normal"]
        self.Algo = configs["algorithm"]
        self.Optmzer = configs["optimizer"]
        self.FixLR = configs["fixlr"]
        self.WDecay = configs["wdecay"]
        self.DShuffle = configs["data_shuffle"]
        self.BatchSize = configs["batch_size"]
        self.Epoch = configs["epoch"]
        self.GlobalLR = configs["global_lr"]
        self.UseCP = configs["critical"]
        self.FIM = configs["fim"]
        self.CThresh = configs["CThresh"]
        self.SOM = configs["server_optim"]
        self.RandNum = configs["rand_num"]
        self.CPR = configs["compression"]

        # paper-style detection step
        self.DetStep = int(configs.get("det_step", 1))
        self.VerboseSched = bool(configs.get("verbose_sched", True))

        # Contribution selection (v4)
        self.UseContribSelect = bool(configs.get("use_contrib_select", False))
        self.ContribBeta = float(configs.get("contrib_beta", 0.90))
        self.ContribTemp = float(configs.get("contrib_temp", 0.70))
        self.ContribMinProb = float(configs.get("contrib_min_prob", 0.01))
        self.ContribEpsUniform = float(configs.get("contrib_eps_uniform", 0.05))
        self.ContribCooldownGamma = float(configs.get("contrib_cooldown_gamma", 0.70))
        self.ContribWarmupRounds = int(configs.get("contrib_warmup_rounds", 5))
        self.ContribSketchDim = int(configs.get("contrib_sketch_dim", 256))
        self.ContribTopKMult = int(configs.get("contrib_topk_mult", 5))
        self.ContribScoreLambda = float(configs.get("contrib_score_lambda", 0.30))
        self.ContribSeed = int(configs.get("contrib_seed", 0))

        # phase-annealed mix params
        self.ContribPhase0End = int(configs.get("contrib_phase0_end", 60))
        self.ContribPhase1End = int(configs.get("contrib_phase1_end", 160))
        self.MixPRandStart = float(configs.get("mix_prand_start", 0.05))
        self.MixPRandEnd = float(configs.get("mix_prand_end", 0.70))
        self.MixMode = str(configs.get("mix_mode", "split"))

        # alignment-weighted contribution update
        self.UseAlignContrib = bool(configs.get("contrib_align", True))
        self.AlignPower = float(configs.get("contrib_align_power", 1.0))
        self.NormClipP = float(configs.get("contrib_norm_clip_p", 0.90))
        self.ContribBetaLate = float(configs.get("contrib_beta_late", 0.75))

        # RNG for uniform choose & mixing
        self._rng = np.random.default_rng(int(self.ContribSeed))

        # Logging
        self.RunID = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.LogRoot = configs.get("log_root", "logs")
        self.LogDir = os.path.join(self.LogRoot, f"criticalfl_v4_{self.RunID}")
        os.makedirs(self.LogDir, exist_ok=True)
        self._t0 = time.time()
        self._round_t0 = None

        self._last_round_sec = ""
        self._last_round_sum_dlen = ""
        self._last_round_uplink_bits_from_dlen32 = ""
        self._last_round_uplink_bits_est = ""
        self._last_round_downlink_bits_est = ""
        self._last_round_uplink_MB_est = ""
        self._last_round_downlink_MB_est = ""
        self._last_round_uplink_keep = ""
        self._last_round_downlink_keep = ""

        self._last_round_mix_prand = ""
        self._last_round_mean_align = ""
        self._last_round_overlap_ratio = ""

        # ---- paper classic: CPCheck detector ----
        self.Detection = CPCheck(
            self.NClients,
            self.PClients,
            alpha=self.Alpha,
            threshold=self.CThresh,
            dataname=self.DataName
        )

        # Uniform selector (fallback)
        self.Selection = RandomGet(self.NClients)
        for c in range(self.NClients):
            self.Selection.register_client(c)

        self.ContribSelector = None
        if self.UseContribSelect:
            self.ContribSelector = ContributionSelectorV4(
                n_clients=self.NClients,
                beta=self.ContribBeta,
                temp=self.ContribTemp,
                min_prob=self.ContribMinProb,
                eps_uniform=self.ContribEpsUniform,
                cooldown_gamma=self.ContribCooldownGamma,
                warmup_rounds=self.ContribWarmupRounds,
                sketch_dim=self.ContribSketchDim,
                topk_mult=self.ContribTopKMult,
                score_lambda=self.ContribScoreLambda,
                seed=self.ContribSeed,
            )

        self.TrainRound = 0
        self.updateIDs = [i for i in range(self.PClients)]  # for detector use at round 1

        self.Server = None
        self.Clients = {}
        self.ClientLoaders = None
        self.TrainLoader = None
        self.TestLoader = None
        self.LogStep = configs["log_step"]

        # CSV schema (paper + v4 diagnostics)
        self.CSV_FIELDS = [
            "run_id", "log_dir",
            "round",
            "test_loss", "test_acc",

            # paper classic criticalfl info
            "det_step", "cthresh",
            "clp", "m_t",
            "selected_clients", "selected_hash",
            "keep_ratio",

            # v4 selector knobs
            "use_contrib_select",
            "contrib_beta", "contrib_temp", "contrib_min_prob", "contrib_eps_uniform",
            "contrib_cooldown_gamma", "contrib_warmup_rounds",
            "contrib_score_lambda", "contrib_sketch_dim",

            # diagnostics
            "mix_prand", "mean_align", "overlap_ratio",

            # comm stats
            "uplink_keep", "downlink_keep",
            "sum_dlen", "uplink_bits_from_dlen32",
            "uplink_bits_est", "downlink_bits_est",
            "uplink_MB_est", "downlink_MB_est",

            "round_sec", "elapsed_sec",
        ]
        self.csv_logger = CSVLogger(self.LogDir, "metrics.csv", self.CSV_FIELDS)

        print(f"[LOG] CSV will be written to: {os.path.join(self.LogDir, 'metrics.csv')}")
        if self.UseContribSelect:
            print(
                f"[LOG] Contribution selection v4 is ON: "
                f"beta={self.ContribBeta} temp={self.ContribTemp} min_prob={self.ContribMinProb} "
                f"eps_uniform={self.ContribEpsUniform} cooldown={self.ContribCooldownGamma} "
                f"warmup_rounds={self.ContribWarmupRounds} score_lambda={self.ContribScoreLambda}"
            )
            print(
                f"[LOG] Mix anneal: T0={self.ContribPhase0End} T1={self.ContribPhase1End} "
                f"prand: {self.MixPRandStart}->{self.MixPRandEnd} mode={self.MixMode}"
            )
            print(
                f"[LOG] Align contrib: {self.UseAlignContrib} power={self.AlignPower} "
                f"norm_clip_p={self.NormClipP} beta_late={self.ContribBetaLate}"
            )

    # =========================
    # Mix / anneal helpers
    # =========================
    def _mix_prand(self, round_idx: int) -> float:
        T0 = self.ContribPhase0End
        T1 = max(self.ContribPhase1End, T0 + 1)
        if round_idx <= T0:
            return 0.0
        if round_idx > T1:
            return 1.0
        t = (round_idx - (T0 + 1)) / float(max(1, T1 - (T0 + 1)))
        return float(self.MixPRandStart + t * (self.MixPRandEnd - self.MixPRandStart))

    def _uniform_choose(self, k: int, exclude=None):
        k = int(k)
        if exclude is None:
            exclude = set()
        else:
            exclude = set(map(int, exclude))
        pool = [i for i in range(self.NClients) if i not in exclude]
        if len(pool) <= 0:
            return []
        k = max(0, min(k, len(pool)))
        if k == 0:
            return []
        return list(self._rng.choice(pool, size=k, replace=False))

    def _anneal_beta(self, round_idx: int) -> float:
        T0 = self.ContribPhase0End
        T1 = max(self.ContribPhase1End, T0 + 1)
        if round_idx <= T0:
            return float(self.ContribBeta)
        if round_idx >= T1:
            return float(self.ContribBetaLate)
        t = (round_idx - T0) / float(T1 - T0)
        return float(self.ContribBeta * (1.0 - t) + self.ContribBetaLate * t)

    # =========================
    # Diversity feature: gradient sketch OR label-hist
    # =========================
    def _grad_sketch_from_client(self, cid: int, dim: int = 256) -> np.ndarray:
        dim = int(dim)
        out = np.zeros(dim, dtype=np.float32)

        c = self.Clients.get(int(cid), None)
        if c is None:
            return out

        lh = getattr(c, "LabelHist", None)
        if lh is not None:
            try:
                arr = np.asarray(lh, dtype=np.float32).reshape(-1)
                if arr.size > 0 and float(np.sum(np.abs(arr))) > 0:
                    s = float(arr.sum())
                    if s > 0:
                        arr = arr / s
                    if arr.size == dim:
                        v = arr
                    elif arr.size > dim:
                        v = arr[:dim]
                    else:
                        v = np.zeros(dim, dtype=np.float32)
                        v[:arr.size] = arr
                    n = float(np.linalg.norm(v))
                    if n > 1e-12:
                        v = v / n
                    return v
            except Exception:
                pass

        g = getattr(c, "GetGrad", None)
        if g is None:
            return out

        j = 0
        try:
            import torch  # noqa
            is_torch = True
        except Exception:
            is_torch = False

        for t in g:
            try:
                if is_torch and hasattr(t, "detach"):
                    arr = t.detach().float().view(-1).cpu().numpy()
                else:
                    arr = np.asarray(t, dtype=np.float32).reshape(-1)
            except Exception:
                continue

            for v in arr:
                b = j % dim
                sgn = 1.0 if (j & 1) == 0 else -1.0
                out[b] += sgn * float(v)
                j += 1

        n = float(np.linalg.norm(out))
        if n > 1e-12:
            out /= n
        return out

    def get_train_datas(self):
        self.ClientLoaders, self.TrainLoader, self.TestLoader, _ = get_loaders(
            self.DataName,
            self.NClients,
            self.IsIID,
            self.Alpha,
            self.Aug,
            False,
            False,
            self.Normal,
            self.DShuffle,
            self.BatchSize
        )

    # =========================
    # Unified comm computation (paper-style estimate)
    # =========================
    def _effective_uplink_keep(self, clp: int) -> float:
        # paper classic: when CLP and compression enabled -> keep 0.2
        if not self.CPR:
            return 1.0
        if not self.UseCP:
            return 1.0
        return 0.20 if int(clp) == 1 else 1.0

    def _effective_downlink_keep(self) -> float:
        return 1.0

    def _calc_and_print_comm(self, round_idx: int, num_selected: int, clp: int, model_bits_dense32: int):
        uplink_keep = self._effective_uplink_keep(clp=clp)
        downlink_keep = self._effective_downlink_keep()

        uplink_bits_est = int(num_selected * model_bits_dense32 * uplink_keep)
        downlink_bits_est = int(num_selected * model_bits_dense32 * downlink_keep)

        uplink_MB_est = uplink_bits_est / 8.0 / (1024.0 * 1024.0)
        downlink_MB_est = downlink_bits_est / 8.0 / (1024.0 * 1024.0)

        self._last_round_uplink_keep = uplink_keep
        self._last_round_downlink_keep = downlink_keep
        self._last_round_uplink_bits_est = uplink_bits_est
        self._last_round_downlink_bits_est = downlink_bits_est
        self._last_round_uplink_MB_est = uplink_MB_est
        self._last_round_downlink_MB_est = downlink_MB_est

        print(
            f"[Comm] round={round_idx:04d} selected={num_selected} "
            f"clp={int(clp)} uplink_keep={uplink_keep:.3f} downlink_keep={downlink_keep:.3f} "
            f"uplink_bits_est={uplink_bits_est} ({uplink_MB_est:.3f} MB) "
            f"downlink_bits_est={downlink_bits_est} ({downlink_MB_est:.3f} MB)"
        )

        if self._last_round_mix_prand != "":
            print(
                f"[Diag] round={round_idx:04d} mix_prand={self._last_round_mix_prand} "
                f"mean_align={self._last_round_mean_align} overlap_ratio={self._last_round_overlap_ratio}"
            )

        if self._last_round_uplink_bits_from_dlen32 != "" and self._last_round_sum_dlen != "":
            try:
                mb2 = float(self._last_round_uplink_bits_from_dlen32) / 8.0 / (1024.0 * 1024.0)
                print(
                    f"[Comm-DLen] round={round_idx:04d} sum_dlen={self._last_round_sum_dlen} "
                    f"uplink_bits_from_dlen32={self._last_round_uplink_bits_from_dlen32} ({mb2:.3f} MB)"
                )
            except Exception:
                pass

    def _write_csv_row(self, teloss, teaccu, clp, m_t, keep_ratio, selected_hash):
        row = {
            "run_id": self.RunID,
            "log_dir": self.LogDir,
            "round": int(self.TrainRound),
            "test_loss": float(teloss),
            "test_acc": float(teaccu),

            "det_step": int(self.DetStep),
            "cthresh": float(self.CThresh),
            "clp": int(clp),
            "m_t": int(m_t),
            "selected_clients": int(len(self.updateIDs)) if self.updateIDs is not None else "",
            "selected_hash": selected_hash,

            "keep_ratio": float(keep_ratio),

            "use_contrib_select": int(self.UseContribSelect),
            "contrib_beta": self.ContribBeta if self.UseContribSelect else "",
            "contrib_temp": self.ContribTemp if self.UseContribSelect else "",
            "contrib_min_prob": self.ContribMinProb if self.UseContribSelect else "",
            "contrib_eps_uniform": self.ContribEpsUniform if self.UseContribSelect else "",
            "contrib_cooldown_gamma": self.ContribCooldownGamma if self.UseContribSelect else "",
            "contrib_warmup_rounds": self.ContribWarmupRounds if self.UseContribSelect else "",
            "contrib_score_lambda": self.ContribScoreLambda if self.UseContribSelect else "",
            "contrib_sketch_dim": self.ContribSketchDim if self.UseContribSelect else "",

            "mix_prand": self._last_round_mix_prand,
            "mean_align": self._last_round_mean_align,
            "overlap_ratio": self._last_round_overlap_ratio,

            "uplink_keep": self._last_round_uplink_keep,
            "downlink_keep": self._last_round_downlink_keep,
            "sum_dlen": self._last_round_sum_dlen,
            "uplink_bits_from_dlen32": self._last_round_uplink_bits_from_dlen32,
            "uplink_bits_est": self._last_round_uplink_bits_est,
            "downlink_bits_est": self._last_round_downlink_bits_est,
            "uplink_MB_est": self._last_round_uplink_MB_est,
            "downlink_MB_est": self._last_round_downlink_MB_est,

            "round_sec": self._last_round_sec,
            "elapsed_sec": time.time() - self._t0,
        }
        self.csv_logger.log(row)

    def logging(self, clp, m_t, keep_ratio, selected_hash):
        teloss, teaccu = self.Server.evaluate(self.TestLoader)
        print(f"[Eval] round={self.TrainRound:04d} test_loss={teloss:.4f} test_acc={teaccu:.4f}")
        self._write_csv_row(teloss, teaccu, clp=clp, m_t=m_t, keep_ratio=keep_ratio, selected_hash=selected_hash)

    def main(self):
        self.get_train_datas()
        self.Server = Server_Sim(self.TrainLoader, load_Model(self.ModelName, self.DataName),
                                 self.LR, self.WDecay, self.FixLR, self.DataName)

        # init clients
        for c in range(self.NClients):
            self.Clients[c] = Client_Sim(
                self.ClientLoaders[c],
                load_Model(self.ModelName, self.DataName),
                self.LR,
                self.WDecay,
                self.Epoch,
                self.FixLR,
                self.Optmzer
            )

        # paper classic init
        NumPartens = self.PClients
        DetStep = self.DetStep

        # round=0 eval
        self._last_round_uplink_keep = ""
        self._last_round_downlink_keep = ""
        self._last_round_sum_dlen = ""
        self._last_round_uplink_bits_from_dlen32 = ""
        self._last_round_uplink_bits_est = ""
        self._last_round_downlink_bits_est = ""
        self._last_round_uplink_MB_est = ""
        self._last_round_downlink_MB_est = ""
        self._last_round_sec = ""

        self._last_round_mix_prand = ""
        self._last_round_mean_align = ""
        self._last_round_overlap_ratio = ""

        self.TrainRound = 0
        self.updateIDs = [i for i in range(NumPartens)]
        self.logging(clp=0, m_t=NumPartens, keep_ratio=1.0, selected_hash=-1)

        # =========================
        # MAIN TRAIN LOOP
        # =========================
        for It in range(self.MaxIter):
            self._round_t0 = time.time()
            self.TrainRound = It + 1

            # -------------------------
            # Paper classic: Detection / CriticalFL decision (NO scheduler branching)
            # -------------------------
            CLP = 0
            keep_ratio = 1.0
            m_t = NumPartens  # will be updated by detection when enabled

            if (It + 1) % DetStep == 0:
                # IMPORTANT: use last-round selected clients gradnorms
                GetNorms = [self.Clients[ky].gradnorm for ky in self.updateIDs] if self.updateIDs else []

                if self.UseCP:
                    self.Detection.recvInfo(GetNorms)
                    m_t, CLP = self.Detection.WinCheck(len(self.updateIDs))

                    # paper compression ratio
                    keep_ratio = 0.20 if (self.CPR and CLP == 1) else 1.0

                    if self.VerboseSched:
                        print(
                            f"[Classic-CriticalFL] round={It + 1:04d} "
                            f"clp={CLP} m_t={m_t} keep_ratio={keep_ratio:.3f} "
                            f"DetStep={DetStep} CThresh={self.CThresh}"
                        )
                else:
                    # no critical -> fixed participants
                    m_t = NumPartens
                    CLP = 0
                    keep_ratio = 1.0

            # apply updated participant number
            NumPartens = int(m_t)

            # -------------------------
            # Choose participants (phase-annealed mix)
            # -------------------------
            updateIDs = None
            prev_ids = set(map(int, self.updateIDs)) if self.updateIDs is not None else set()

            prand = 1.0
            if self.UseContribSelect and (self.ContribSelector is not None):
                prand = float(self._mix_prand(self.TrainRound))
            prand = max(0.0, min(1.0, prand))
            self._last_round_mix_prand = prand

            if self.UseContribSelect and (self.ContribSelector is not None):
                feat_fn = lambda cid: self._grad_sketch_from_client(cid, dim=self.ContribSketchDim)

                if prand <= 1e-12:
                    updateIDs = self.ContribSelector.select(m=NumPartens, round_idx=self.TrainRound, feat_fn=feat_fn)
                elif prand >= 1.0 - 1e-12:
                    updateIDs = self._uniform_choose(NumPartens)
                else:
                    if self.MixMode == "coin":
                        if self._rng.random() < prand:
                            updateIDs = self._uniform_choose(NumPartens)
                        else:
                            updateIDs = self.ContribSelector.select(m=NumPartens, round_idx=self.TrainRound, feat_fn=feat_fn)
                    else:
                        k_rand = int(round(prand * NumPartens))
                        k_rand = max(0, min(k_rand, NumPartens))
                        k_contrib = NumPartens - k_rand

                        ids_contrib = []
                        if k_contrib > 0:
                            ids_contrib = self.ContribSelector.select(m=k_contrib, round_idx=self.TrainRound, feat_fn=feat_fn)
                        ids_rand = self._uniform_choose(k_rand, exclude=ids_contrib)
                        updateIDs = list(map(int, ids_contrib)) + list(map(int, ids_rand))

            if updateIDs is None or len(updateIDs) <= 0:
                updateIDs = self.Selection.select_participant(NumPartens)

            cur_ids = set(map(int, updateIDs))
            if len(cur_ids) > 0:
                self._last_round_overlap_ratio = float(len(cur_ids.intersection(prev_ids))) / float(len(cur_ids))
            else:
                self._last_round_overlap_ratio = ""

            try:
                _ids_sorted = sorted(list(map(int, updateIDs)))
                selected_hash = int(abs(hash(tuple(_ids_sorted))) % (10 ** 9))
            except Exception:
                selected_hash = -1

            self.updateIDs = updateIDs

            # -------------------------
            # REAL TRAINING + COMM + AGG
            # -------------------------
            GlobalParms = self.Server.getParas()
            LrNow = self.Server.getLR()

            TransLens = []
            TransParas = []
            TransVecs = []
            selected_gradnorms = []

            for ky in updateIDs:
                if self.GlobalLR:
                    self.Clients[ky].updateLR(LrNow)

                # downlink full model
                self.Clients[ky].updateParas(GlobalParms)

                # local train
                Nvec = self.Clients[ky].selftrain()
                selected_gradnorms.append(self.Clients[ky].gradnorm)

                ParasNow = self.Clients[ky].getParas()

                # paper-style CPR: when CLP -> compress (keep 0.2)
                if self.CPR and self.UseCP and int(CLP) == 1:
                    ParasNow = self.Clients[ky].getKParas()

                LenNow = self.Clients[ky].DLen
                TransLens.append(LenNow)
                TransParas.append(ParasNow)
                TransVecs.append(Nvec)

            # -------------------------
            # contribution EMA update (alignment-weighted)
            # -------------------------
            self._last_round_mean_align = ""
            if self.UseContribSelect and (self.ContribSelector is not None):
                try:
                    self.ContribSelector.beta = float(self._anneal_beta(self.TrainRound))

                    contrib_vals = list(map(float, selected_gradnorms))

                    if len(contrib_vals) > 0:
                        p = max(0.50, min(0.999, float(self.NormClipP)))
                        clip_v = float(np.quantile(np.asarray(contrib_vals, dtype=np.float64), p))
                        if clip_v > 0:
                            contrib_vals = [min(v, clip_v) for v in contrib_vals]

                    if self.UseAlignContrib and len(updateIDs) == len(contrib_vals) and len(updateIDs) > 0:
                        feats = [self._grad_sketch_from_client(int(cid), dim=self.ContribSketchDim) for cid in updateIDs]
                        M = np.stack(feats, axis=0)
                        mean_feat = np.mean(M, axis=0)
                        n_mean = float(np.linalg.norm(mean_feat))
                        if n_mean > 1e-12:
                            mean_feat = mean_feat / n_mean

                        aligns, new_vals = [], []
                        pwr = max(0.0, float(self.AlignPower))

                        for v, f in zip(contrib_vals, feats):
                            nf = float(np.linalg.norm(f))
                            if nf <= 1e-12 or n_mean <= 1e-12:
                                a = 0.0
                            else:
                                ff = f / nf
                                a = float(np.dot(ff, mean_feat))
                                a = max(a, 0.0)  # relu
                            aligns.append(a)
                            w = float(a ** pwr)
                            new_vals.append(float(v) * w)

                        contrib_vals = new_vals
                        self._last_round_mean_align = float(np.mean(np.asarray(aligns, dtype=np.float64))) if len(aligns) > 0 else ""

                    self.ContribSelector.update_from_round(updateIDs, contrib_vals, round_idx=self.TrainRound)

                except Exception as e:
                    print(f"[WARN] Contribution EMA update failed on round {self.TrainRound}: {e}")

            # server aggregation
            TauEffs = []
            SLen = np.sum(TransLens) if len(TransLens) > 0 else 0.0
            if SLen <= 0:
                SLen = 1.0

            for k in range(len(TransLens)):
                TauEffs.append(TransLens[k] / SLen * TransVecs[k])
            TauEff = np.sum(TauEffs)

            for k in range(len(TransLens)):
                GPara = TransParas[k]
                GLen = TransLens[k] / SLen
                GNvec = TauEff / TransVecs[k]
                self.Server.recvInfo(GPara, GLen, GNvec)
            self.Server.aggParas(self.SOM)

            # VRL branch
            if self.Optmzer == "VRL":
                GlobalParms = self.Server.getParas()
                for ky in updateIDs:
                    self.Clients[ky].updateParas(GlobalParms)
                    LSteps = self.Clients[ky].local_steps
                    self.Clients[ky].optimizer.update_delta(LSteps)

            # round time + comm
            self._last_round_sec = time.time() - self._round_t0
            self._last_round_sum_dlen = int(SLen)

            try:
                self._last_round_uplink_bits_from_dlen32 = int(SLen * 32)
            except Exception:
                self._last_round_uplink_bits_from_dlen32 = ""

            # paper-style model bits:
            # if your Settings/Sims have a function to compute dense32 bits, use it here.
            # Otherwise, estimate by "sum_dlen * 32 / selected" is NOT stable, so keep a constant placeholder.
            # >>> IMPORTANT <<<
            # For consistent plotting, you should set model_bits_dense32 from your model arch.
            # If you already output "uplink_bits_from_dlen32", plotting script can use that too.
            model_bits_dense32 = int(self._last_round_uplink_bits_from_dlen32) if self._last_round_uplink_bits_from_dlen32 != "" else 0

            self._calc_and_print_comm(
                round_idx=self.TrainRound,
                num_selected=len(updateIDs),
                clp=int(CLP) if self.UseCP else 0,
                model_bits_dense32=model_bits_dense32,
            )

            # evaluation
            if (It + 1) % self.LogStep == 0:
                self.logging(clp=CLP, m_t=NumPartens, keep_ratio=keep_ratio, selected_hash=selected_hash)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="CriticalFL (classic paper logic only) + Contribution Selection v4")

    parser.add_argument("--dname", type=str, default="fmnist")
    parser.add_argument("--mname", type=str, default="alex")
    parser.add_argument("--nclients", type=int, default=128)
    parser.add_argument("--pclients", type=int, default=16)
    parser.add_argument("--iters", type=int, default=200)
    parser.add_argument("--epoch", type=int, default=3)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--learning_rate", type=float, default=0.01)
    parser.add_argument("--wdecay", type=float, default=1e-5)
    parser.add_argument("--alpha", type=float, default=0.5)
    parser.add_argument("--CThresh", type=float, default=0.01)
    parser.add_argument("--optimizer", type=str, default="SGD", choices=["SGD", "VRL", "FedProx", "FedNova"])
    parser.add_argument("--server_optim", type=str, default="none", choices=["none", "Adam", "Adag", "Yogi"])

    parser.add_argument("--critical", action="store_true", default=True)
    parser.add_argument("--no_critical", action="store_false", dest="critical")
    parser.add_argument("--compression", action="store_true", default=True)
    parser.add_argument("--no_compression", action="store_false", dest="compression")

    # paper classic: detection step
    parser.add_argument("--det_step", type=int, default=1)
    parser.add_argument("--verbose_sched", action="store_true", default=True)
    parser.add_argument("--quiet_sched", action="store_false", dest="verbose_sched")

    parser.add_argument("--log_root", type=str, default="logs")

    # record experiment args/configs/meta
    parser.add_argument("--record_mode", type=str, default="json",
                        choices=["json", "yaml", "txt"],
                        help="How to record run parameters into log_dir: json/yaml/txt")

    # contribution select v4
    parser.add_argument("--contrib_select", action="store_true", default=True)
    parser.add_argument("--no_contrib_select", action="store_false", dest="contrib_select")

    parser.add_argument("--contrib_beta", type=float, default=0.90)
    parser.add_argument("--contrib_temp", type=float, default=0.70)
    parser.add_argument("--contrib_min_prob", type=float, default=0.01)
    parser.add_argument("--contrib_eps_uniform", type=float, default=0.05)
    parser.add_argument("--contrib_cooldown_gamma", type=float, default=0.70)
    parser.add_argument("--contrib_warmup_rounds", type=int, default=5)
    parser.add_argument("--contrib_sketch_dim", type=int, default=256)
    parser.add_argument("--contrib_topk_mult", type=int, default=5)
    parser.add_argument("--contrib_score_lambda", type=float, default=0.30)
    parser.add_argument("--contrib_seed", type=int, default=0)

    # annealed mix
    parser.add_argument("--contrib_phase0_end", type=int, default=60)
    parser.add_argument("--contrib_phase1_end", type=int, default=160)
    parser.add_argument("--mix_prand_start", type=float, default=0.05)
    parser.add_argument("--mix_prand_end", type=float, default=0.75)
    parser.add_argument("--mix_mode", type=str, default="split", choices=["coin", "split"])

    # alignment-weighted contribution
    parser.add_argument("--contrib_align", action="store_true", default=True)
    parser.add_argument("--no_contrib_align", action="store_false", dest="contrib_align")
    parser.add_argument("--contrib_align_power", type=float, default=1.0)
    parser.add_argument("--contrib_norm_clip_p", type=float, default=0.90)
    parser.add_argument("--contrib_beta_late", type=float, default=0.75)

    args = parser.parse_args()

    # ---- Build Configs ----
    Configs = {}
    Configs["dname"] = args.dname
    Configs["mname"] = args.mname
    Configs["algorithm"] = "CriticalFL"
    Configs["nclients"] = args.nclients
    Configs["pclients"] = args.pclients
    Configs["learning_rate"] = args.learning_rate
    Configs["critical"] = args.critical
    Configs["compression"] = args.compression
    Configs["normal"] = True
    Configs["fixlr"] = False
    Configs["global_lr"] = True
    Configs["aug"] = False
    Configs["data_shuffle"] = True
    Configs["fim"] = False
    Configs["isIID"] = False
    Configs["rand_num"] = False
    Configs["epoch"] = args.epoch
    Configs["batch_size"] = args.batch_size
    Configs["iters"] = args.iters
    Configs["log_step"] = 1
    Configs["wdecay"] = args.wdecay
    Configs["CThresh"] = args.CThresh
    Configs["optimizer"] = args.optimizer
    Configs["server_optim"] = None if args.server_optim == "none" else args.server_optim
    Configs["alpha"] = args.alpha

    # paper classic only
    Configs["det_step"] = args.det_step
    Configs["verbose_sched"] = args.verbose_sched

    Configs["log_root"] = args.log_root

    # v4
    Configs["use_contrib_select"] = args.contrib_select
    Configs["contrib_beta"] = args.contrib_beta
    Configs["contrib_temp"] = args.contrib_temp
    Configs["contrib_min_prob"] = args.contrib_min_prob
    Configs["contrib_eps_uniform"] = args.contrib_eps_uniform
    Configs["contrib_cooldown_gamma"] = args.contrib_cooldown_gamma
    Configs["contrib_warmup_rounds"] = args.contrib_warmup_rounds
    Configs["contrib_sketch_dim"] = args.contrib_sketch_dim
    Configs["contrib_topk_mult"] = args.contrib_topk_mult
    Configs["contrib_score_lambda"] = args.contrib_score_lambda
    Configs["contrib_seed"] = args.contrib_seed

    Configs["contrib_phase0_end"] = args.contrib_phase0_end
    Configs["contrib_phase1_end"] = args.contrib_phase1_end
    Configs["mix_prand_start"] = args.mix_prand_start
    Configs["mix_prand_end"] = args.mix_prand_end
    Configs["mix_mode"] = args.mix_mode

    Configs["contrib_align"] = args.contrib_align
    Configs["contrib_align_power"] = args.contrib_align_power
    Configs["contrib_norm_clip_p"] = args.contrib_norm_clip_p
    Configs["contrib_beta_late"] = args.contrib_beta_late

    # ---- Instantiate ----
    FLSim = FL_Proc(Configs)

    # ---- Record all params ----
    args_dict = vars(args)
    configs_dict = Configs
    meta_dict = {
        "run_id": FLSim.RunID,
        "log_dir": FLSim.LogDir,
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES", ""),
        "time_start": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "python_pid": os.getpid(),
        "hostname": os.uname().nodename if hasattr(os, "uname") else "",
        "record_mode": args.record_mode,
    }

    record_experiment(
        log_dir=FLSim.LogDir,
        mode=args.record_mode,
        args_dict=args_dict,
        configs_dict=configs_dict,
        meta_dict=meta_dict
    )
    print(f"[LOG] Run parameters recorded in: {FLSim.LogDir} (mode={args.record_mode})")

    # ---- Go ----
    FLSim.main()
