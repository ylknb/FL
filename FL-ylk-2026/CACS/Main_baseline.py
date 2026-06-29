from Sims import *
from Settings import *

import argparse
import os
import numpy as np
import csv
import time
from datetime import datetime

# Optional: Budgeted-CriticalFL scheduler (switchable)
from budgeted_scheduler import (
    CLPStrengthDetector,
    BudgetedScheduler,
    count_model_bits_dense32_from_state_dict,
)

os.environ["CUDA_VISIBLE_DEVICES"] = '1'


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
        self.Ratios = {}
        self.RandNum = configs["rand_num"]
        self.CPR = configs["compression"]

        # Scheduler mode:
        #   - "classic"  : original CriticalFL (CPCheck + adaptive participants)
        #   - "budgeted" : explicit uplink budget per round
        self.SchedulerMode = configs.get("scheduler", "classic").lower()

        # ---- Detection / scheduling knobs ----
        self.DetStep = int(configs.get("det_step", 1))

        # Budgeted detector knobs (only used when scheduler=="budgeted")
        self.BWindow = int(configs.get("budget_window", 10))
        self.BWarmup = int(configs.get("budget_warmup_rounds", 5))
        self.BPerturb = float(configs.get("budget_perturb_ratio", 0.75))

        # Budgeted scheduler knobs (only used when scheduler=="budgeted")
        self.UplinkBudgetBits = configs.get("uplink_budget_bits", None)
        self.BKeepCLP = float(configs.get("budget_keep_clp", 0.20))
        self.BKeepNonCLP = float(configs.get("budget_keep_nonclp", 1.00))
        self.BKeepMin = float(configs.get("budget_keep_min", 0.02))
        self.BKeepMax = float(configs.get("budget_keep_max", 1.00))
        self.BCompressScope = str(configs.get("budget_compress_scope", "clp"))
        self.BAllowGrow = bool(configs.get("budget_allow_grow", True))
        self.VerboseSched = bool(configs.get("verbose_sched", True))

        # NEW: budget align mode
        # fixed   -> use --uplink_budget_bits
        # classic -> auto set per-round budget to match CPCheck.WinCheck's participant evolution + classic keep rule
        self.BudgetAlign = configs.get("budget_align", "fixed").lower()

        # ---- Logging / CSV ----
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.RunID = f"{self.Algo}_{self.DataName}_{self.ModelName}_N{self.NClients}_m{self.PClients}_a{self.Alpha}_{stamp}"
        self.LogRoot = configs.get("log_root", "logs")
        self.LogDir = os.path.join(self.LogRoot, f"criticalfl_{self.RunID}")
        os.makedirs(self.LogDir, exist_ok=True)
        self._t0 = time.time()
        self._round_t0 = None

        # per-round cached stats for CSV
        self._last_round_sec = ""
        self._last_round_sum_dlen = ""
        self._last_round_uplink_bits_from_dlen32 = ""
        self._last_round_uplink_bits_est = ""
        self._last_round_downlink_bits_est = ""
        self._last_round_uplink_MB_est = ""
        self._last_round_downlink_MB_est = ""
        self._last_round_uplink_keep = ""
        self._last_round_downlink_keep = ""

        # Last scheduling snapshot (will be written together with eval)
        self.LastSched = {
            "scheduler": self.SchedulerMode,
            "budget_align": self.BudgetAlign,
            "det_step": self.DetStep,
            "cthresh": self.CThresh,
            "clp": "",
            "m_t": "",
            "selected_clients": "",
            "keep_ratio": 1.0,
            "strength": "",
            "uplink_budget_bits": "",
            "est_uplink_bits": "",
        }

        self.GModel = load_Model(self.ModelName, self.DataName)

        # Pre-compute dense FP32 model bits (used by budgeted scheduler)
        self.ModelBitsDense32 = count_model_bits_dense32_from_state_dict(self.GModel.state_dict())

        self.Server = None
        self.Clients = {}
        self.ClientLoaders = None
        self.TrainLoader = None
        self.TestLoader = None
        self.LogStep = configs["log_step"]

        self.updateIDs = []
        for i in range(self.PClients):
            self.updateIDs.append(i)

        # Classic CriticalFL detector (from your repo)
        self.Detection = CPCheck(
            self.NClients,
            self.PClients,
            alpha=self.Alpha,
            threshold=self.CThresh,
            dataname=self.DataName
        )

        # Budgeted-CriticalFL detector + scheduler
        self.StrengthDetector = None
        self.Budgeted = None
        if self.SchedulerMode == "budgeted":
            self.StrengthDetector = CLPStrengthDetector(
                n_clients=self.NClients,
                p_clients=self.PClients,
                window=self.BWindow,
                threshold=self.CThresh,
                warmup_rounds=self.BWarmup,
                perturb_ratio=self.BPerturb,
            )
            self.Budgeted = BudgetedScheduler(
                model_bits_dense32=self.ModelBitsDense32,
                n_clients=self.NClients,
                p_clients=self.PClients,
                keep_clp=self.BKeepCLP,
                keep_nonclp=self.BKeepNonCLP,
                keep_min=self.BKeepMin,
                keep_max=self.BKeepMax,
                allow_grow_under_budget=self.BAllowGrow,
                compress_scope=self.BCompressScope,
            )

        # ----------------------------
        # NEW: alignment state (replicate CPCheck.WinCheck participant update)
        # ----------------------------
        # CPCheck uses: Pert=0.75; CMaxLim=int(clients*Pert); CMinLim=int(partens*1); Achieve flag
        self.AlignAchieve = False
        self.AlignCMaxLim = int(self.NClients * 0.75)
        self.AlignCMinLim = int(self.PClients * 1)
        self.AlignPrevCNum = int(self.PClients)  # "CNum" passed into WinCheck is len(updateIDs) from previous round

        self.Selection = RandomGet(self.NClients)
        self.TrainRound = 0
        self.RoundKeepRatio = 1.0

        # CSV columns (superset)
        self.CSV_FIELDS = [
            "run_id", "log_dir",
            "round",
            "test_loss", "test_acc",

            "scheduler", "budget_align", "det_step", "cthresh",
            "clp", "m_t", "selected_clients",
            "keep_ratio", "strength",
            "uplink_budget_bits", "est_uplink_bits",
            "model_bits_dense32",

            # comm stats
            "uplink_keep", "downlink_keep",
            "sum_dlen", "uplink_bits_from_dlen32",
            "uplink_bits_est", "downlink_bits_est",
            "uplink_MB_est", "downlink_MB_est",

            "round_sec", "elapsed_sec",
        ]
        self.csv_logger = CSVLogger(self.LogDir, "metrics.csv", self.CSV_FIELDS)

        print(f"[LOG] CSV will be written to: {os.path.join(self.LogDir, 'metrics.csv')}")

    def get_train_datas(self):
        self.ClientLoaders, self.TrainLoader, self.TestLoader, Stat = get_loaders(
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
    # Unified comm computation (always print)
    # =========================
    def _effective_uplink_keep(self, use_cp: bool, scheduler: str, clp: int, keep_ratio_budgeted: float) -> float:
        """
        What actually happens in THIS script:
        - If compression off => 1.0
        - If UseCP==False => this script never applies compression (so 1.0)
        - classic: compress only when CLP==1 (getKParas), keep=0.2
        - budgeted: compress when keep_ratio < 1.0 (getKParasRatio)
        """
        if not self.CPR:
            return 1.0
        if not use_cp:
            return 1.0

        if scheduler == "classic":
            return 0.20 if int(clp) == 1 else 1.0
        if scheduler == "budgeted":
            kr = float(keep_ratio_budgeted)
            return kr if kr < 1.0 else 1.0
        return 1.0

    def _effective_downlink_keep(self) -> float:
        """
        In your current code, server always sends full GlobalParms to clients.
        No downlink compression is implemented here.
        """
        return 1.0

    def _calc_and_print_comm(self, round_idx: int, num_selected: int, clp: int):
        uplink_keep = self._effective_uplink_keep(
            use_cp=self.UseCP,
            scheduler=self.SchedulerMode,
            clp=clp,
            keep_ratio_budgeted=self.RoundKeepRatio
        )
        downlink_keep = self._effective_downlink_keep()

        uplink_bits_est = int(num_selected * self.ModelBitsDense32 * uplink_keep)
        downlink_bits_est = int(num_selected * self.ModelBitsDense32 * downlink_keep)

        uplink_MB_est = uplink_bits_est / 8.0 / (1024.0 * 1024.0)
        downlink_MB_est = downlink_bits_est / 8.0 / (1024.0 * 1024.0)

        # cache for CSV
        self._last_round_uplink_keep = uplink_keep
        self._last_round_downlink_keep = downlink_keep
        self._last_round_uplink_bits_est = uplink_bits_est
        self._last_round_downlink_bits_est = downlink_bits_est
        self._last_round_uplink_MB_est = uplink_MB_est
        self._last_round_downlink_MB_est = downlink_MB_est

        # print (ALWAYS)
        print(
            f"[Comm] round={round_idx:04d} selected={num_selected} "
            f"uplink_keep={uplink_keep:.3f} downlink_keep={downlink_keep:.3f} "
            f"uplink_bits_est={uplink_bits_est} ({uplink_MB_est:.3f} MB) "
            f"downlink_bits_est={downlink_bits_est} ({downlink_MB_est:.3f} MB)"
        )

        # also print the dlen-based uplink if available
        if self._last_round_uplink_bits_from_dlen32 != "" and self._last_round_sum_dlen != "":
            try:
                mb2 = float(self._last_round_uplink_bits_from_dlen32) / 8.0 / (1024.0 * 1024.0)
                print(
                    f"[Comm-DLen] round={round_idx:04d} sum_dlen={self._last_round_sum_dlen} "
                    f"uplink_bits_from_dlen32={self._last_round_uplink_bits_from_dlen32} ({mb2:.3f} MB)"
                )
            except Exception:
                pass

    # =========================
    # NEW: replicate CPCheck.WinCheck participant update for budget alignment
    # =========================
    def _classic_next_cnum_like_wincheck(self, current_cnum: int, clp_flag: int) -> int:
        """
        Mirror your CPCheck.WinCheck(CNum) update rule GIVEN Is (=clp_flag).
        We must also mirror Achieve logic:
          if CNum == CMaxLim: Achieve=True
          if Is==1 and Achieve==False: CNum=min(CMaxLim, CNum*2)
          if Is==0: Reduce=max(int(CNum/2),1); CNum=max(CMinLim, CNum-Reduce)
        """
        cnum = int(current_cnum)

        if cnum == self.AlignCMaxLim:
            self.AlignAchieve = True

        if int(clp_flag) == 1 and (self.AlignAchieve is False):
            cnum = min(self.AlignCMaxLim, cnum * 2)

        if int(clp_flag) == 0:
            reduce = max(int(cnum / 2), 1)
            cnum = max(self.AlignCMinLim, cnum - reduce)

        return int(cnum)

    def logging(self):
        teloss, teaccu = self.Server.evaluate(self.TestLoader)
        print(f"[Eval] round={self.TrainRound:04d} test_loss={teloss:.4f} test_acc={teaccu:.4f}")

        # write CSV (one row per eval)
        row = {
            "run_id": self.RunID,
            "log_dir": self.LogDir,
            "round": int(self.TrainRound),
            "test_loss": float(teloss),
            "test_acc": float(teaccu),

            "scheduler": self.LastSched.get("scheduler", ""),
            "budget_align": self.LastSched.get("budget_align", ""),
            "det_step": self.LastSched.get("det_step", ""),
            "cthresh": self.LastSched.get("cthresh", ""),

            "clp": self.LastSched.get("clp", ""),
            "m_t": self.LastSched.get("m_t", ""),
            "selected_clients": self.LastSched.get("selected_clients", ""),

            "keep_ratio": self.LastSched.get("keep_ratio", ""),
            "strength": self.LastSched.get("strength", ""),

            "uplink_budget_bits": self.LastSched.get("uplink_budget_bits", ""),
            "est_uplink_bits": self.LastSched.get("est_uplink_bits", ""),

            "model_bits_dense32": int(self.ModelBitsDense32),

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

    def main(self):
        self.get_train_datas()
        self.Server = Server_Sim(self.TrainLoader, self.GModel, self.LR, self.WDecay, self.FixLR, self.DataName)

        for c in range(self.NClients):
            self.Clients[c] = Client_Sim(
                self.ClientLoaders[c],
                self.GModel,
                self.LR,
                self.WDecay,
                self.Epoch,
                self.FixLR,
                self.Optmzer
            )
            self.Selection.register_client(c)

        NumPartens = self.PClients
        DetStep = self.DetStep

        # round=0 eval (no comm)
        self._last_round_uplink_keep = ""
        self._last_round_downlink_keep = ""
        self._last_round_sum_dlen = ""
        self._last_round_uplink_bits_from_dlen32 = ""
        self._last_round_uplink_bits_est = ""
        self._last_round_downlink_bits_est = ""
        self._last_round_uplink_MB_est = ""
        self._last_round_downlink_MB_est = ""
        self._last_round_sec = ""
        self.logging()

        CLP = 1
        self.RoundKeepRatio = 1.0

        for It in range(self.MaxIter):
            self._round_t0 = time.time()
            self.TrainRound = It + 1

            # -------------------------
            # Detection / Scheduling
            # -------------------------
            if (It + 1) % DetStep == 0:
                CLP = 0
                GetNorms = []
                for ky in self.updateIDs:
                    GetNorms.append(self.Clients[ky].gradnorm)

                if self.UseCP:
                    if self.SchedulerMode == "classic":
                        self.Detection.recvInfo(GetNorms)
                        NumPartens, CLP = self.Detection.WinCheck(len(self.updateIDs))
                        self.RoundKeepRatio = 0.20 if (self.CPR and CLP == 1) else 1.0

                        self.LastSched.update({
                            "scheduler": "classic",
                            "budget_align": self.BudgetAlign,
                            "det_step": DetStep,
                            "cthresh": self.CThresh,
                            "clp": int(CLP),
                            "m_t": int(NumPartens),
                            "keep_ratio": float(self.RoundKeepRatio),
                            "strength": "",
                            "uplink_budget_bits": "",
                            "est_uplink_bits": "",
                        })

                        if self.VerboseSched:
                            print(
                                f"[Classic-CriticalFL] round={It+1:04d} "
                                f"clp={CLP} m_t={NumPartens} keep_ratio={self.RoundKeepRatio:.3f} "
                                f"DetStep={DetStep} CThresh={self.CThresh}"
                            )

                    elif self.SchedulerMode == "budgeted":
                        # Update strength detector
                        self.StrengthDetector.update(GetNorms)
                        stats = self.StrengthDetector.compute(current_participants=len(self.updateIDs))

                        # ---------------------------------------------------------
                        # Budget bits: fixed OR align-to-classic(participant rule from WinCheck)
                        # ---------------------------------------------------------
                        if self.BudgetAlign == "classic":
                            clp_flag = int(stats.clp_flag)

                            # IMPORTANT: CNum in WinCheck is "len(updateIDs)" of previous round
                            current_cnum = int(len(self.updateIDs))
                            m_t_paper = self._classic_next_cnum_like_wincheck(current_cnum, clp_flag)

                            # classic keep: compress only when CLP==1
                            if not self.CPR:
                                keep_paper = 1.0
                            else:
                                keep_paper = 0.20 if clp_flag == 1 else 1.0

                            budget_bits = int(m_t_paper * self.ModelBitsDense32 * keep_paper)

                            if self.VerboseSched:
                                print(
                                    f"[Budget-Align:classic] round={It+1:04d} "
                                    f"prev_selected={current_cnum} clp={clp_flag} "
                                    f"m_t_paper={m_t_paper} keep_paper={keep_paper:.3f} "
                                    f"budget_bits={budget_bits}"
                                )
                        else:
                            # fixed
                            if self.UplinkBudgetBits is None:
                                base_keep = 0.20 if self.CPR else 1.0
                                budget_bits = int(self.PClients * self.ModelBitsDense32 * base_keep)
                            else:
                                budget_bits = int(self.UplinkBudgetBits)

                        decision = self.Budgeted.step(budget_bits=budget_bits, stats=stats)
                        NumPartens = decision.participants
                        CLP = int(stats.clp_flag)
                        self.RoundKeepRatio = decision.keep_ratio

                        self.LastSched.update({
                            "scheduler": "budgeted",
                            "budget_align": self.BudgetAlign,
                            "det_step": DetStep,
                            "cthresh": self.CThresh,
                            "clp": int(CLP),
                            "m_t": int(NumPartens),
                            "keep_ratio": float(self.RoundKeepRatio),
                            "strength": float(stats.strength),
                            "uplink_budget_bits": int(budget_bits),
                            "est_uplink_bits": int(decision.est_uplink_bits),
                        })

                        if self.VerboseSched:
                            print(
                                f"[Budgeted-CriticalFL] round={It+1:04d} "
                                f"strength={stats.strength:.3f} clp={CLP} "
                                f"m_t={NumPartens} keep_ratio={self.RoundKeepRatio:.3f} "
                                f"uplink_budget_bits={budget_bits} est_uplink_bits={decision.est_uplink_bits}"
                            )
                    else:
                        raise ValueError(f"Unknown scheduler mode: {self.SchedulerMode}")
                else:
                    # UseCP=False -> keep sched snapshot consistent
                    self.LastSched.update({
                        "scheduler": self.SchedulerMode,
                        "budget_align": self.BudgetAlign,
                        "det_step": DetStep,
                        "cthresh": self.CThresh,
                        "clp": "",
                        "m_t": int(NumPartens),
                        "keep_ratio": 1.0,
                        "strength": "",
                        "uplink_budget_bits": "",
                        "est_uplink_bits": "",
                    })

            # Random participants option (if CP off)
            if (self.UseCP is False) and (self.RandNum is True):
                P1 = 0.5
                P2 = 0.5
                prob = np.random.rand()
                if prob <= P1:
                    NumPartens = self.PClients + int(self.PClients)
                if prob >= P2:
                    NumPartens = self.PClients - int(self.PClients / 2)

            # -------------------------
            # Train round
            # -------------------------
            updateIDs = self.Selection.select_participant(NumPartens)
            self.LastSched["selected_clients"] = int(len(updateIDs))

            GlobalParms = self.Server.getParas()
            LrNow = self.Server.getLR()
            TransLens = []
            TransParas = []
            TransVecs = []

            for ky in updateIDs:
                if self.GlobalLR:
                    self.Clients[ky].updateLR(LrNow)

                # downlink happens here (full in this script)
                self.Clients[ky].updateParas(GlobalParms)
                Nvec = self.Clients[ky].selftrain()

                ParasNow = self.Clients[ky].getParas()

                # Compression switch (classic or budgeted)
                if self.CPR and self.UseCP:
                    if self.SchedulerMode == "classic":
                        if CLP == 1:
                            ParasNow = self.Clients[ky].getKParas()
                    elif self.SchedulerMode == "budgeted":
                        if self.RoundKeepRatio < 1.0:
                            ParasNow = self.Clients[ky].getKParasRatio(self.RoundKeepRatio)

                LenNow = self.Clients[ky].DLen
                TransLens.append(LenNow)
                TransParas.append(ParasNow)
                TransVecs.append(Nvec)

            TauEffs = []
            SLen = np.sum(TransLens)
            for k in range(len(TransLens)):
                TauEffs.append(TransLens[k] / SLen * TransVecs[k])
            TauEff = np.sum(TauEffs)

            for k in range(len(TransLens)):
                GPara = TransParas[k]
                GLen = TransLens[k] / SLen
                GNvec = TauEff / TransVecs[k]
                self.Server.recvInfo(GPara, GLen, GNvec)
            self.Server.aggParas(self.SOM)

            if self.Optmzer == "VRL":
                GlobalParms = self.Server.getParas()
                for ky in updateIDs:
                    self.Clients[ky].updateParas(GlobalParms)
                    LSteps = self.Clients[ky].local_steps
                    self.Clients[ky].optimizer.update_delta(LSteps)

            # update for next round's detection window (CPCheck uses these)
            self.updateIDs = updateIDs

            # ---- round time + comm snapshot ----
            self._last_round_sec = time.time() - self._round_t0
            self._last_round_sum_dlen = int(SLen)

            # DLen-based uplink estimate (keep your original idea)
            try:
                self._last_round_uplink_bits_from_dlen32 = int(SLen * 32)
            except Exception:
                self._last_round_uplink_bits_from_dlen32 = ""

            # ALWAYS print uplink + downlink (regardless of scheme)
            self._calc_and_print_comm(
                round_idx=self.TrainRound,
                num_selected=len(updateIDs),
                clp=int(CLP) if self.UseCP else 0
            )

            # Logging (evaluation)
            if (It + 1) % self.LogStep == 0:
                self.logging()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="CriticalFL / Budgeted-CriticalFL (switchable scheduler)")
    parser.add_argument("--dname", type=str, default="cifar10")
    parser.add_argument("--mname", type=str, default="alex")
    parser.add_argument("--nclients", type=int, default=128)
    parser.add_argument("--pclients", type=int, default=16)
    parser.add_argument("--iters", type=int, default=100)
    parser.add_argument("--epoch", type=int, default=3)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--learning_rate", type=float, default=0.01)
    parser.add_argument("--wdecay", type=float, default=1e-5)
    parser.add_argument("--alpha", type=float, default=0.5)
    parser.add_argument("--CThresh", type=float, default=0.01)
    parser.add_argument("--optimizer", type=str, default="SGD", choices=["SGD", "VRL", "FedProx", "FedNova"])
    parser.add_argument("--server_optim", type=str, default="none", choices=["none", "Adam", "Adag", "Yogi"])

    # Original switches
    parser.add_argument("--critical", action="store_true", default=True)
    parser.add_argument("--no_critical", action="store_false", dest="critical")
    parser.add_argument("--compression", action="store_true", default=True)
    parser.add_argument("--no_compression", action="store_false", dest="compression")

    # New scheduler switch
    parser.add_argument("--scheduler", type=str, default="classic", choices=["classic", "budgeted"],
                        help="classic=original CPCheck; budgeted=explicit uplink budget scheduler")

    # Detection period
    parser.add_argument("--det_step", type=int, default=1, help="Run CLP detection/scheduling every det_step rounds")

    # Budgeted detector knobs
    parser.add_argument("--budget_window", type=int, default=10)
    parser.add_argument("--budget_warmup_rounds", type=int, default=5)
    parser.add_argument("--budget_perturb_ratio", type=float, default=0.75)

    # Budget constraint (fixed)
    parser.add_argument("--uplink_budget_bits", type=int, default=1229100032,
                        help="Per-round uplink budget (bits). Used when --budget_align fixed.")

    # NEW: budget align
    parser.add_argument("--budget_align", type=str, default="classic", choices=["fixed", "classic"],
                        help="fixed=use uplink_budget_bits; classic=auto set budget to match CPCheck.WinCheck behavior")

    # Budgeted keep ratio knobs
    parser.add_argument("--budget_keep_clp", type=float, default=0.20)
    parser.add_argument("--budget_keep_nonclp", type=float, default=1.00)
    parser.add_argument("--budget_keep_min", type=float, default=0.02)
    parser.add_argument("--budget_keep_max", type=float, default=1.00)
    parser.add_argument("--budget_compress_scope", type=str, default="clp", choices=["clp", "always"])

    parser.add_argument("--budget_allow_grow", action="store_true", default=True)
    parser.add_argument("--no_budget_allow_grow", action="store_false", dest="budget_allow_grow")

    parser.add_argument("--verbose_sched", action="store_true", default=True)
    parser.add_argument("--quiet_sched", action="store_false", dest="verbose_sched")

    # log root
    parser.add_argument("--log_root", type=str, default="logs", help="Where to write metrics.csv")

    args = parser.parse_args()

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

    # New knobs
    Configs["scheduler"] = args.scheduler
    Configs["det_step"] = args.det_step

    Configs["budget_window"] = args.budget_window
    Configs["budget_warmup_rounds"] = args.budget_warmup_rounds
    Configs["budget_perturb_ratio"] = args.budget_perturb_ratio

    Configs["uplink_budget_bits"] = args.uplink_budget_bits
    Configs["budget_align"] = args.budget_align

    Configs["budget_keep_clp"] = args.budget_keep_clp
    Configs["budget_keep_nonclp"] = args.budget_keep_nonclp
    Configs["budget_keep_min"] = args.budget_keep_min
    Configs["budget_keep_max"] = args.budget_keep_max
    Configs["budget_compress_scope"] = args.budget_compress_scope
    Configs["budget_allow_grow"] = args.budget_allow_grow
    Configs["verbose_sched"] = args.verbose_sched

    Configs["log_root"] = args.log_root

    FLSim = FL_Proc(Configs)
    FLSim.main()
