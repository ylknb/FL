import os
import csv
import time
import uuid
from datetime import datetime

import numpy as np

from Sims import *
from Settings import *

os.environ["CUDA_VISIBLE_DEVICES"] = '4'


class FL_Proc:
    def __init__(self, configs):
        self.DataName = configs["dname"]
        self.ModelName = configs["mname"]
        self.NClients = configs["nclients"]
        self.PClients = configs["pclients"]
        self.IsIID = configs["isIID"]     # 注意：这里会传给Util.get_loaders的 isnoniid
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
        self.UseCP = configs["critical"]          # FedAvg要False
        self.FIM = configs["fim"]
        self.CThresh = configs["CThresh"]
        self.SOM = configs["server_optim"]        # FedAvg要None
        self.RandNum = configs["rand_num"]
        self.CPR = configs["compression"]         # FedAvg要False
        self.LogStep = configs["log_step"]

        # ===== run meta =====
        # 你可以按需自定义 run_id 的命名规则
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.RunID = f"{self.Algo}_{self.DataName}_{self.ModelName}_N{self.NClients}_m{self.PClients}_a{self.Alpha}_{stamp}"
        self.LogDir = os.path.join("logs", self.RunID)
        os.makedirs(self.LogDir, exist_ok=True)
        self.CsvPath = os.path.join(self.LogDir, "metrics.csv")

        # ===== sched placeholders (for schema compat) =====
        self.LastSched = {
            "m_t": "",
            "keep_ratio": "",
            "strength": "",
            "uplink_budget_bits": "",
            "est_uplink_bits": "",
        }

        # ===== model bits (dense fp32 baseline) =====
        self.GModel = load_Model(self.ModelName, self.DataName)
        self.ModelBitsDense32 = self._calc_model_bits_dense32(self.GModel)

        # ===== runtime holders =====
        self.Server = None
        self.Clients = {}
        self.ClientLoaders = None
        self.TrainLoader = None
        self.TestLoader = None

        self.updateIDs = list(range(self.PClients))
        self.Detection = CPCheck(self.NClients, self.PClients, alpha=self.Alpha,
                                 threshold=self.CThresh, dataname=self.DataName)
        self.Selection = RandomGet(self.NClients)
        self.TrainRound = 0

        # ===== per-round stats (filled every round) =====
        self._t0 = time.time()
        self._last_round_uplink_keep = 1.0
        self._last_round_downlink_keep = 1.0
        self._last_round_sum_dlen = 0
        self._last_round_uplink_bits_from_dlen32 = 0
        self._last_round_uplink_bits_est = 0
        self._last_round_downlink_bits_est = 0
        self._last_round_uplink_MB_est = 0.0
        self._last_round_downlink_MB_est = 0.0
        self._last_round_sec = 0.0

        # CSV writer
        self._csv_f = open(self.CsvPath, "w", newline="", encoding="utf-8")
        self._csv_writer = None
        self._csv_header_written = False

    @staticmethod
    def _calc_model_bits_dense32(model):
        # 统计所有参数元素个数 * 32bits
        total_elems = 0
        for p in model.parameters():
            total_elems += int(p.numel())
        return int(total_elems * 32)

    @staticmethod
    def _bits_to_MB(bits: int) -> float:
        # 1 byte = 8 bits; 1 MB = 1024^2 bytes
        return float(bits) / 8.0 / (1024.0 * 1024.0)

    def _ensure_csv_writer(self, row: dict):
        if self._csv_writer is None:
            fieldnames = list(row.keys())
            self._csv_writer = csv.DictWriter(self._csv_f, fieldnames=fieldnames)
        if not self._csv_header_written:
            self._csv_writer.writeheader()
            self._csv_header_written = True

    def _write_csv_row(self, row: dict):
        self._ensure_csv_writer(row)
        self._csv_writer.writerow(row)
        self._csv_f.flush()

    def close(self):
        try:
            if self._csv_f:
                self._csv_f.close()
        except Exception:
            pass

    def get_train_datas(self):
        self.ClientLoaders, self.TrainLoader, self.TestLoader, Stat = get_loaders(
            self.DataName, self.NClients,
            self.IsIID,          # 注意：传入的是 isnoniid
            self.Alpha, self.Aug,
            False, False,
            self.Normal,
            self.DShuffle,
            self.BatchSize
        )

    # ========= 你的日志结构：打印 + 写CSV =========
    def logging(self):
        teloss, teaccu = self.Server.evaluate(self.TestLoader)
        print(f"[Eval] round={self.TrainRound:04d} test_loss={teloss:.4f} test_acc={teaccu:.4f}")

        # write CSV (one row per eval) —— 按你给的字段结构
        row = {
            "run_id": self.RunID,
            "log_dir": self.LogDir,
            "round": int(self.TrainRound),
            "test_loss": float(teloss),
            "test_acc": float(teaccu),

            "m_t": self.LastSched.get("m_t", ""),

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
        self._write_csv_row(row)

    def main(self):
        self.get_train_datas()

        # === Server ===
        self.Server = Server_Sim(self.TrainLoader, self.GModel, self.LR, self.WDecay, self.FixLR, self.DataName)

        # === Clients ===
        for c in range(self.NClients):
            self.Clients[c] = Client_Sim(
                self.ClientLoaders[c], self.GModel, self.LR, self.WDecay,
                self.Epoch, self.FixLR, self.Optmzer
            )
            self.Selection.register_client(c)

        NumPartens = self.PClients
        DetStep = 2

        # round=0 eval（此时还没通信，估算字段保持0/1）
        self.TrainRound = 0
        self._last_round_uplink_keep = 1.0
        self._last_round_downlink_keep = 1.0
        self._last_round_sum_dlen = 0
        self._last_round_uplink_bits_from_dlen32 = 0
        self._last_round_uplink_bits_est = 0
        self._last_round_downlink_bits_est = 0
        self._last_round_uplink_MB_est = 0.0
        self._last_round_downlink_MB_est = 0.0
        self._last_round_sec = 0.0
        self.logging()

        CLP = 1

        for It in range(self.MaxIter):
            t_round0 = time.time()
            self.TrainRound = It + 1

            # === 关键期检测（FedAvg要关闭，所以这段不会改变NumPartens）===
            if (It + 1) % DetStep == 0:
                CLP = 0
                GetNorms = [self.Clients[ky].gradnorm for ky in self.updateIDs]
                if self.UseCP:
                    self.Detection.recvInfo(GetNorms)
                    NumPartens, CLP = self.Detection.WinCheck(len(self.updateIDs))

            # === 随机参与人数波动（FedAvg baseline一般也关掉）===
            if (self.UseCP == False) and (self.RandNum == True):
                P1, P2 = 0.5, 0.5
                prob = np.random.rand()
                if prob <= P1:
                    NumPartens = self.PClients + int(self.PClients)
                if prob >= P2:
                    NumPartens = self.PClients - int(self.PClients / 2)

            updateIDs = self.Selection.select_participant(NumPartens)

            GlobalParms = self.Server.getParas()
            LrNow = self.Server.getLR()

            TransLens, TransParas, TransVecs = [], [], []
            for ky in updateIDs:
                if self.GlobalLR:
                    self.Clients[ky].updateLR(LrNow)
                self.Clients[ky].updateParas(GlobalParms)

                Nvec = self.Clients[ky].selftrain()   # SGD => Nvec=1
                ParasNow = self.Clients[ky].getParas()

                # FedAvg要关闭压缩
                if self.CPR and CLP == 1:
                    ParasNow = self.Clients[ky].getKParas()

                LenNow = self.Clients[ky].DLen
                TransLens.append(LenNow)
                TransParas.append(ParasNow)
                TransVecs.append(Nvec)

            # === FedNova相关缩放：SGD时会退化为Scale=1，不影响FedAvg ===
            TauEffs = []
            SLen = np.sum(TransLens) if len(TransLens) > 0 else 1.0
            for k in range(len(TransLens)):
                TauEffs.append(TransLens[k] / SLen * TransVecs[k])
            TauEff = np.sum(TauEffs) if len(TauEffs) > 0 else 1.0

            for k in range(len(TransLens)):
                GPara = TransParas[k]
                GLen = TransLens[k] / SLen
                GNvec = TauEff / TransVecs[k]
                self.Server.recvInfo(GPara, GLen, GNvec)

            self.Server.aggParas(self.SOM)

            # ======= 统计本轮通信量（估算） =======
            # FedAvg：每个参与客户端 uplink 上传完整模型（dense32）
            #         downlink 收到完整全局模型（dense32）
            self.updateIDs = updateIDs
            self._last_round_sum_dlen = int(np.sum(TransLens)) if len(TransLens) > 0 else 0

            self._last_round_uplink_keep = 1.0
            self._last_round_downlink_keep = 1.0

            # bits_from_dlen32：你给的字段名里带 dlen，这里按“参与客户端数 * dense32”记录（与dlen无关，但字段保留）
            n_part = int(len(updateIDs))
            self._last_round_uplink_bits_from_dlen32 = int(n_part * self.ModelBitsDense32)

            self._last_round_uplink_bits_est = int(n_part * self.ModelBitsDense32 * self._last_round_uplink_keep)
            self._last_round_downlink_bits_est = int(n_part * self.ModelBitsDense32 * self._last_round_downlink_keep)

            self._last_round_uplink_MB_est = self._bits_to_MB(self._last_round_uplink_bits_est)
            self._last_round_downlink_MB_est = self._bits_to_MB(self._last_round_downlink_bits_est)

            self._last_round_sec = float(time.time() - t_round0)

            # ======= logging & CSV =======
            if (It + 1) % self.LogStep == 0:
                self.logging()

        self.close()


if __name__ == '__main__':
    Configs = {}

    # ===== FedAvg baseline 推荐配置 =====
    Configs['dname'] = "cifar10"
    Configs["mname"] = "alex"
    Configs["algorithm"] = "FedAvg"

    Configs['nclients'] = 128
    Configs['pclients'] = 16

    Configs["learning_rate"] = 0.01
    Configs["wdecay"] = 1e-5
    Configs["epoch"] = 3
    Configs["batch_size"] = 16
    Configs["iters"] = 200
    Configs["log_step"] = 1

    # IID / non-IID（注意命名反了：isIID传给isnoniid）
    # - 想跑 non-IID Dirichlet(alpha)：isIID=True
    # - 想跑 IID：isIID=False
    Configs['isIID'] = False
    Configs["alpha"] = 0.1

    # 数据增强/归一化/打乱
    Configs["aug"] = False
    Configs["normal"] = True
    Configs["data_shuffle"] = True

    # ===== 这4个是关键：FedAvg就这样设 =====
    Configs["optimizer"] = "SGD"
    Configs["critical"] = False
    Configs["compression"] = False
    Configs["server_optim"] = None

    # 其他（baseline建议关闭）
    Configs["fixlr"] = False
    Configs["global_lr"] = True
    Configs["fim"] = False
    Configs["rand_num"] = False
    Configs["CThresh"] = 0.01

    FLSim = FL_Proc(Configs)
    FLSim.main()
