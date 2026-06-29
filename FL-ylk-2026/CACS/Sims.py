import numpy as np
from Settings import *
from Util import *
from Optim import VRL as OP1
from Optim import FedProx as OP2
from Optim import FedNova as OP3

class Client_Sim:
    def __init__(self, Loader, Model, Lr, wdecay, epoch=1, fixlr=False, optzer="SGD", sgd_momentum=0.0):
        """
        sgd_momentum:
          - 标准 FedAvg: 0.0
          - 工程常用: 0.9（更快，但严格讲是带动量的 FedAvg/FedAvgM）
        """
        self.TrainData = cp.deepcopy(Loader)

        # dataset length
        self.DLen = 0
        for batch_id, (inputs, targets) in enumerate(self.TrainData):
            inputs, targets = inputs.to(device), targets.to(device)
            self.DLen += len(inputs)

        # Label histogram (optional)
        self.LabelHist = None
        try:
            num_classes = 10
            hist = np.zeros(int(num_classes), dtype=np.float32)
            for _batch_id, (_x, _y) in enumerate(self.TrainData):
                if torch.is_tensor(_y):
                    y_np = _y.detach().cpu().numpy().reshape(-1)
                else:
                    y_np = np.asarray(_y).reshape(-1)
                for _c in y_np:
                    if 0 <= int(_c) < len(hist):
                        hist[int(_c)] += 1.0
            s = float(hist.sum())
            if s > 0:
                hist /= s
            self.LabelHist = hist
        except Exception:
            self.LabelHist = None

        self.Model = cp.deepcopy(Model)
        self.Optzer = optzer
        self.Wdecay = wdecay
        self.Epoch = epoch

        # FedProx parameter
        self.Mu = 0.001

        self.Round = 0
        self.LR = Lr
        self.decay_step = 10
        self.decay_rate = 0.9

        self.GetGrad = None
        self.local_steps = 1

        self.loss_fn = nn.CrossEntropyLoss()
        self.FixLR = fixlr
        self.gradnorm = 0
        self.trainloss = 0
        self.difloss = 0

        # FedAvg momentum (SGD)
        self.SGDMomentum = float(sgd_momentum)

        # 关键修复：VRL optimizer 只在 Optzer == "VRL" 时创建
        self.optimizer = None
        if self.Optzer == "VRL":
            self.optimizer = OP1.VRL(
                self.Model.parameters(),
                lr=self.LR,
                momentum=0.9,
                weight_decay=self.Wdecay,
                vrl=True,
                local=True
            )

    def reload_data(self, loader):
        self.TrainData = cp.deepcopy(loader)

    def getParas(self):
        return cp.deepcopy(self.Model.state_dict())

    def getKParas(self):
        return self.getKParasRatio(keep_ratio=0.20)

    def getKParasRatio(self, keep_ratio: float = 0.20):
        keep_ratio = float(keep_ratio)
        if keep_ratio >= 1.0 or self.GetGrad is None:
            return self.getParas()
        keep_ratio = max(min(keep_ratio, 1.0), 1e-6)

        NP = []
        for ky in self.GetGrad.keys():
            if "bias" in ky or "weight" in ky:
                GNow = self.GetGrad[ky]
                NP += list(GNow.detach().abs().cpu().numpy().reshape(-1))
        if len(NP) == 0:
            return self.getParas()
        NP = np.asarray(NP)

        pct = 100.0 * (1.0 - keep_ratio)
        pct = min(max(pct, 0.0), 100.0)
        Cut = np.percentile(NP, pct)

        GParas = cp.deepcopy(self.Model.state_dict())
        for ky in GParas.keys():
            if ("bias" in ky) or ("weight" in ky):
                if ky in self.GetGrad.keys():
                    GParas[ky] = GParas[ky] * (self.GetGrad[ky].detach().abs() >= Cut)
        return GParas

    def updateParas(self, Paras):
        self.Model.load_state_dict(Paras)

    def updateLR(self, lr):
        self.LR = lr
        self.decay_rate = 1

    def getLR(self):
        return self.LR

    def compModelDelta(self, model_1, model_2):
        sd1 = model_1.state_dict()
        sd2 = model_2.state_dict()
        Res = cp.deepcopy(model_1)
        for key in sd1:
            sd1[key] = sd1[key] - sd2[key]
        Res.load_state_dict(sd1)
        return Res

    def genState(self, TL):
        Res = self.getParas()
        C = 0
        for ky in Res.keys():
            Res[ky] = TL[C]
            C += 1
        return Res

    def selftrain(self, control_local=None, control_global=None):
        self.Round += 1
        BeforeParas = self.getParas()

        if self.Round % self.decay_step == 0:
            self.LR *= self.decay_rate

        # 选择本地优化器（互斥、不会互相污染）
        if self.Optzer == "SGD":
            optimizer = torch.optim.SGD(
                self.Model.parameters(),
                lr=self.LR,
                momentum=0.9,   # 默认 0.0 => 标准 FedAvg
                weight_decay=self.Wdecay
            )
        elif self.Optzer == "FedProx":
            optimizer = OP2.FedProx(
                self.Model.parameters(),
                lr=self.LR,
                momentum=0.9,
                weight_decay=self.Wdecay,
                mu=self.Mu
            )
        elif self.Optzer == "FedNova":
            optimizer = OP3.FedNova(
                self.Model.parameters(),
                lr=self.LR,
                momentum=0.9,
                weight_decay=self.Wdecay
            )
        elif self.Optzer == "VRL":
            # VRL 必须有 self.optimizer
            if self.optimizer is None:
                # 防御式：避免配置错误导致 None
                self.optimizer = OP1.VRL(
                    self.Model.parameters(),
                    lr=self.LR,
                    momentum=0.9,
                    weight_decay=self.Wdecay,
                    vrl=True,
                    local=True
                )
            optimizer = self.optimizer
            # 只在 VRL 下设置 lr
            optimizer.param_groups[0]['lr'] = self.LR
        else:
            raise ValueError(f"Unknown optimizer: {self.Optzer}")

        self.gradnorm = 0
        self.trainloss = 0
        self.difloss = 0

        SLoss = []
        GNorm = []
        new_loss_fn = nn.CrossEntropyLoss()

        self.Model.train()
        Local_Steps = 0

        for r in range(self.Epoch):
            sum_loss = 0
            grad_norm = 0
            C = 0

            for batch_id, (inputs, targets) in enumerate(self.TrainData):
                C += 1
                inputs, targets = inputs.to(device), targets.to(device)

                outputs = self.Model(inputs)
                optimizer.zero_grad()

                loss = self.loss_fn(outputs, targets)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.Model.parameters(), 10)
                optimizer.step()

                # 统计梯度范数（用于 CriticalFL 的检测）
                temp_norm = 0
                for parms in self.Model.parameters():
                    if parms.grad is None:
                        continue
                    gnorm = parms.grad.detach().data.norm(2)
                    temp_norm = temp_norm + (gnorm.item()) ** 2
                grad_norm = grad_norm + temp_norm

                # difloss（保留你原逻辑）
                newoutputs = self.Model(inputs)
                newloss = new_loss_fn(newoutputs, targets)
                self.difloss = self.difloss + loss.item() - newloss.item()

                # 如果你想统计训练 loss，可以解开这行
                # sum_loss += loss.item()

            # 这里保持你的原写法（sum_loss 目前是 0，不影响训练，只影响 trainloss 记录）
            SLoss.append(sum_loss / C)
            GNorm.append(grad_norm)
            Local_Steps = C

        self.trainloss = float(np.mean(SLoss))
        Lrnow = self.getLR()
        self.gradnorm = float(np.mean(GNorm)) * float(Lrnow)
        self.local_steps = Local_Steps * self.Epoch

        # VRL 的额外更新（只在 VRL 下）
        if self.Optzer == "VRL" and self.optimizer is not None:
            self.optimizer.update_params()

        # FedNova 的归一化向量
        NVec = 1
        if self.Optzer == "FedNova":
            NVec = optimizer.local_normalizing_vec

        AfterParas = self.getParas()
        self.GetGrad = minusParas(AfterParas, BeforeParas)

        return NVec

    def evaluate(self, loader=None, max_samples=100000):
        self.Model.eval()
        loss, correct, samples, iters = 0, 0, 0, 0
        loss_fn = nn.CrossEntropyLoss()
        if loader is None:
            loader = self.TrainData
        with torch.no_grad():
            for i, (x, y) in enumerate(loader):
                x, y = x.to(device), y.to(device)
                y_ = self.Model(x)
                _, preds = torch.max(y_.data, 1)
                correct += (preds == y).sum().item()
                loss += loss_fn(y_, y).item()
                samples += y_.shape[0]
                iters += 1
                if samples >= max_samples:
                    break
        return correct / samples, loss / iters



class Server_Sim:
    def __init__(self, Loader, Model, Lr, wdecay=0, Fixlr=False, Dname="cifar10"):
        self.TrainData = cp.deepcopy(Loader)
        self.DLen = 0
        for batch_id, (inputs, targets) in enumerate(self.TrainData):
            inputs, targets = inputs.to(device), targets.to(device)
            self.DLen += len(inputs)
        # Label histogram (for diversity-aware client selection)
        # NOTE: targets may be tensor on GPU; move to CPU numpy
        self.LabelHist = None
        try:
            num_classes = 10
            hist = np.zeros(int(num_classes), dtype=np.float32)
            for _batch_id, (_x, _y) in enumerate(self.TrainData):
                if torch.is_tensor(_y):
                    y_np = _y.detach().cpu().numpy().reshape(-1)
                else:
                    y_np = np.asarray(_y).reshape(-1)
                for _c in y_np:
                    if 0 <= int(_c) < len(hist):
                        hist[int(_c)] += 1.0
            s = float(hist.sum())
            if s > 0:
                hist /= s
            self.LabelHist = hist
        except Exception:
            self.LabelHist = None

        self.Model = cp.deepcopy(Model)
        self.optimizer = torch.optim.SGD(self.Model.parameters(), lr=Lr, momentum=0.9, weight_decay=wdecay)
        self.scheduler = torch.optim.lr_scheduler.StepLR(self.optimizer, step_size=1, gamma=0.9)
        self.loss_fn = nn.CrossEntropyLoss()
        self.FixLr = Fixlr
        self.RecvParas = []
        self.RecvLens = []
        self.RecvScale = []
        self.RecvAs = []
        self.LStep = 0
        self.CStep = 0
        self.Eta = 0.01
        self.Beta1 = 0.5
        self.Beta2 = 0.9
        self.Tau = 0.001
        self.Vt = None
        self.Mt = None
        self.Round = 0

    def reload_data(self, loader):
        self.TestData = cp.deepcopy(loader)

    def getParas(self):
        GParas = cp.deepcopy(self.Model.state_dict())
        return GParas

    def getLR(self):
        LR = self.optimizer.state_dict()['param_groups'][0]['lr']
        return LR

    def updateParas(self, Paras):
        self.Model.load_state_dict(Paras)

    def getMinus(self, P1, P2, sign=1):
        Res = cp.deepcopy(P1)
        for ky in Res.keys():
            Mparas = P2[ky] - P1[ky] * sign
            Res[ky] = Mparas
        return Res

    def avgParas(self, Paras, Ps, Scale):
        Res = cp.deepcopy(Paras[0])
        Lens = []
        for i in range(len(Ps)):
            Lens.append(Ps[i] * Scale[i])
        Sum = np.sum(Lens)
        for ky in Res.keys():
            Mparas = 0
            for i in range(len(Paras)):
                Pi = Lens[i] / Sum
                Mparas += Paras[i][ky] * Pi
            Res[ky] = Mparas
        return Res

    def avgEleParas(self, Paras, Ps, Scale):
        Res = cp.deepcopy(Paras[0])
        Lens = []
        for i in range(len(Ps)):
            Lens.append(Ps[i] * Scale[i])
        for ky in Res.keys():
            Mparas = 0
            Mask = 0
            for i in range(len(Paras)):
                Mask += ((Paras[i][ky] > 0) + (Paras[i][ky] < 0)) * Lens[i]
                Mparas += Paras[i][ky] * Lens[i]
            Mask = Mask + (Mask == 0) * 0.000001
            Res[ky] = Mparas / Mask
        return Res

    def Adagrad(self, Grad):
        for ky in Grad.keys():
            self.Vt[ky] = self.Vt[ky] + 0.25 * Grad[ky] ** 2

    def Yogi(self, Grad):
        for ky in Grad.keys():
            Vt = self.Vt[ky]
            self.Vt[ky] = Vt - (1 - self.Beta2) * Grad[ky] ** 2 * torch.sign(Vt - Grad[ky] ** 2)

    def Adam(self, Grad):
        for ky in Grad.keys():
            Vt = self.Vt[ky]
            self.Vt[ky] = self.Beta2 * Vt + (1 - self.Beta2) * Grad[ky] ** 2

    def aggParas(self, Optim="Yogi"):
        self.Round += 1
        Disc = 0.9

        GParas = self.avgEleParas(self.RecvParas, self.RecvLens, self.RecvScale)
        if Optim != None and self.Round < 10:
            if self.Vt == None:
                self.Vt = cp.deepcopy(GParas)
                for ky in GParas.keys():
                    G = GParas[ky]
                    Gen = torch.zeros_like(G) + self.Tau ** 2
                    self.Vt[ky] = Gen

            GetGrad = cp.deepcopy(GParas)
            BParas = self.getParas()
            for ky in BParas.keys():
                grad = GParas[ky] - BParas[ky]
                GetGrad[ky] = grad

            if Optim == "Adag":
                self.Adagrad(GetGrad)
            if Optim == "Adam":
                self.Adam(GetGrad)
            if Optim == "Yogi":
                self.Yogi(GetGrad)

            if self.Mt == None:
                self.Mt = cp.deepcopy(GetGrad)

            for ky in self.Mt.keys():
                self.Mt[ky] = self.Mt[ky] * self.Beta1 + GetGrad[ky] * (1 - self.Beta1)

            for ky in GetGrad.keys():
                NewGrad = self.Mt[ky] / (torch.sqrt(self.Vt[ky]) + self.Tau)
                In = 0
                if "weight" in ky:
                    In = 1
                if "bias" in ky:
                    In = 1
                if In == 1:
                    Eta = torch.median(torch.sqrt(self.Vt[ky]) + self.Tau)
                    GParas[ky] = BParas[ky] + Eta * NewGrad

            self.Eta *= Disc
            self.Eta = max(self.Eta, self.Tau)

        self.updateParas(GParas)
        self.RecvParas = []
        self.RecvLens = []
        self.RecvScale = []

        if self.FixLr == False:
            self.optimizer.step()
            self.scheduler.step()

    def recvInfo(self, Para, Len, Scale):
        self.RecvParas.append(Para)
        self.RecvLens.append(Len)
        self.RecvScale.append(Scale)

    def evaluate(self, loader=None, max_samples=100000):
        self.Model.eval()

        loss, correct, samples, iters = 0, 0, 0, 0
        if loader == None:
            loader = self.TrainData

        with torch.no_grad():
            for i, (x, y) in enumerate(loader):
                x, y = x.to(device), y.to(device)
                # print(y)
                y_ = self.Model(x)
                _, preds = torch.max(y_.data, 1)
                loss += self.loss_fn(y_, y).item()

                correct += (preds == y).sum().item()
                samples += y_.shape[0]
                iters += 1

                if samples >= max_samples:
                    break

        return loss / iters, correct / samples

    def saveModel(self, Path):
        torch.save(self.Model, Path)

    def fim(self, loader=None, max_samples=5000):
        if loader == None:
            loader = cp.deepcopy(self.TrainData)

        self.Model.eval()
        Ts = []
        K = 10000
        Trs = []
        KLs = []
        samples = 0
        for i, (x, y) in enumerate(loader):
            x, y = list(x.cpu().detach().numpy()), list(y.cpu().detach().numpy())
            for j in range(len(x)):
                Ts.append([x[j], y[j]])
            if len(Ts) > K:
                TLoader = torch.utils.data.DataLoader(dataset=Ts, batch_size=500, shuffle=False)
                F_Diag = FIM(
                    model=self.Model,
                    loader=TLoader,
                    representation=PMatDiag,
                    n_output=10,
                    variant="classif_logits",
                    device="cuda"
                )
                Tr = F_Diag.trace().item()
                Trs.append(Tr)
                Ts = []

                Vec = PVector.from_model(self.Model)
                KL = F_Diag.vTMv(Vec).item()
                KLs.append(KL)

            samples += len(x)
            if samples >= max_samples:
                break

        if len(Ts) >= 100:
            TLoader = torch.utils.data.DataLoader(dataset=Ts, batch_size=500, shuffle=False)
            F_Diag = FIM(
                model=self.Model,
                loader=TLoader,
                representation=PMatDiag,
                n_output=10,
                variant="classif_logits",
                device="cuda"
            )
            Tr = F_Diag.trace().item()
            Trs.append(Tr)

        Tr = np.mean(Trs)
        return Tr







