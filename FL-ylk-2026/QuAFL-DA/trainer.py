# trainer.py
import pandas as pd
import torch
from torch import Tensor
from typing import Tuple, List, Callable
import random
import warnings
import math
from datetime import datetime

warnings.filterwarnings("ignore")

import pdb
import time

from quantizer import *
from server import *
from client import *
from dataset_manager import *
from model_manager import *
from utils import *

from threading import Thread


class Trainer:
    SLOW_CLIENTS_RATIO = None

    def __init__(self, algorithm, dataset_name, client_count, train_sets_list, test_set,
                 local_step, group_count, quantizer, initial_model, log_period,
                 gpu_ids, server_averaging=True, client_averaging=True, **kwargs):

        self.algorithm = algorithm
        self.dataset_name = dataset_name
        self.gpu_ids = gpu_ids
        self.initial_model = initial_model
        batch_size = get_batch_size(dataset_name)
        self.optimizer = get_optimizer(dataset_name)
        self.criterion = get_criterion(dataset_name)

        self.server = Server(initial_model, self.criterion, quantizer, gpu_id=gpu_ids[0])
        self.client_count = client_count  # N: number of clients
        self.clients = []

        # K: local max steps before each possible interaction
        self.LOCAL_STEP = local_step

        # S: how many clients per server interaction
        self.GROUP_COUNT = group_count

        self.log_period = log_period
        test_batch_size = 1000 if dataset_name in ["cifar 10", "celeba"] else 2000
        self.test_loader = data.DataLoader(
            test_set,
            batch_size=test_batch_size,
            shuffle=True,
            num_workers=6
        )
        if len(train_sets_list) == 1:
            self.train_loader = data.DataLoader(
                train_sets_list[0],
                batch_size=test_batch_size,
                shuffle=True,
                num_workers=6
            )
        else:
            self.train_loader = None

        self.history = []
        self.last_tested = 0
        self.setup_clients(train_sets_list, batch_size, quantizer, initial_model, gpu_ids)

        self.server_averaging = server_averaging
        self.client_averaging = client_averaging

        self.total_transferred_bits = 0
        self.b = kwargs.get('bits', 32)

        # 你原来的 alpha2：作为延迟惩罚系数的默认值（外部可覆盖）
        self.alpha2 = float(kwargs.get("alpha_penalty", kwargs.get("alpha2", 0.5)))

        # 本次实验的唯一时间戳（同一次 run 固定不变，用于日志文件名避免覆盖/混写）
        self.run_stamp = datetime.now().strftime("%Y%m%d_%H%M%S")

        # ============================================================
        # 日志命名相关（按你的要求）
        # 1) 非异构：alpha 使用 1
        # 2) 慢客户端率：使用 Trainer.SLOW_CLIENTS_RATIO（或传入 slow_clients_ratio）
        # 3) 文件名里的 lr 使用“初始学习率”，后续 scheduler 改 lr 不影响文件名
        # ============================================================
        self.alpha = kwargs.get("alpha", 1)  # 默认 1（非异构）
        self.slow_ratio = (
            kwargs.get("slow_clients_ratio", None)
            if kwargs.get("slow_clients_ratio", None) is not None
            else (Trainer.SLOW_CLIENTS_RATIO if Trainer.SLOW_CLIENTS_RATIO is not None else "NA")
        )

        self.lr_init = None     # 训练开始时设置一次，用于文件名（固定不变）
        self.lr_current = None  # 仅用于你内部调试/显示，不参与命名

        # ============================================================
        # ✅ 消融开关（核心新增）
        # importance_mode:
        #   - "da"        : 步数 + 延迟（默认，等价你现在的 DA）
        #   - "steps"     : 仅步数感知
        #   - "staleness" : 仅延迟感知
        #   - "equal"     : 等权（相当于关闭两者）
        # ============================================================
        self.importance_mode = str(kwargs.get("importance_mode", "da")).lower()
        if self.importance_mode not in ["da", "steps", "staleness", "equal"]:
            print(f"[WARN] importance_mode={self.importance_mode} invalid, fallback to 'da'.")
            self.importance_mode = "da"

        # 归一化参考尺度的倍数（外部可调；默认给 5，与你当前代码一致）
        self.ref_steps_mult = float(kwargs.get("ref_steps_mult", 5.0))
        self.ref_staleness_mult = float(kwargs.get("ref_staleness_mult", 5.0))

    # ------------------------------------------------------------------
    # 客户端初始化
    # ------------------------------------------------------------------
    def setup_clients(self, train_sets_list, batch_size, quantizer, initial_model, gpu_ids):
        shared_dataset = len(train_sets_list) == 1
        gpu_count = len(self.gpu_ids)

        slow_ratio = Trainer.SLOW_CLIENTS_RATIO if Trainer.SLOW_CLIENTS_RATIO is not None else 0.0
        slow_client_count = math.ceil(slow_ratio * self.client_count)

        for i in range(self.client_count):
            if shared_dataset:
                sampler = torch.utils.data.distributed.DistributedSampler(
                    train_sets_list[0],
                    self.client_count,
                    i,
                    shuffle=True
                )
                dataloader_i = data.DataLoader(
                    train_sets_list[0],
                    batch_size=batch_size,
                    num_workers=2,
                    sampler=sampler
                )
            else:
                dataloader_i = data.DataLoader(
                    train_sets_list[i],
                    batch_size=batch_size,
                    num_workers=2,
                    shuffle=True
                )

            fast = i > (slow_client_count - 1)
            client_i = Client(
                index=i,
                model=initial_model,
                optimizer=self.optimizer,
                criterion=self.criterion,
                dataloader=dataloader_i,
                quantizer=quantizer,
                gpu_id=self.gpu_ids[i % gpu_count],
                fast=fast
            )
            self.clients.append(client_i)
            print(f"Client {i + 1} is added to the population as a {'fast' if fast else 'slow'} client.")
        print(f"There are {slow_client_count} slow clients and {self.client_count - slow_client_count} fast clients.")

    # ------------------------------------------------------------------
    # QuAFL 原始版本
    # ------------------------------------------------------------------
    def train_client(self, client, lr, p, server_SD, client_dictionary_mode, server_model_ratio_on_client):
        max_steps = self.LOCAL_STEP
        run_time, taken_steps = client.run_until(
            lr * (1 / (1 - p) if self.server_averaging else 1),
            self.server.time,
            max_steps
        )
        client_dict = client.get_model_dictionary(quantized=True, mode=client_dictionary_mode)
        self.send_dict_to_server(client_dict)
        self.server.seen_local_steps += taken_steps

        client.average_with_server_SD(server_SD, server_model_ratio_on_client)
        client.time = self.server.time

    def train_quantized_fl(self, lr, time_limit, decreasing):
        real_time = time.time()
        self.diverged = False

        # lr_current 会变，但文件名只用 lr_init
        self.lr_current = lr

        p = 1 / (self.GROUP_COUNT + 1)  # Server ratio in averaging
        print(self.client_averaging, self.server_averaging)
        server_model_ratio_on_client = p if self.client_averaging else 1
        server_model_ratio_on_server = p if self.server_averaging else 0
        client_dictionary_mode = "state"
        self.test()
        lr_factor = 1

        while self.server.time < time_limit:
            # time-based LR scheduler（只更新 lr_current，不影响 lr_init 文件名）
            if (self.server.time > time_limit * 0.6 and lr_factor == 1 and decreasing):
                lr_factor = 0.5
                lr *= 0.5
                self.lr_current = lr
                print(f"The lr is {lr} from now!")
            elif (self.server.time > time_limit * 0.8 and lr_factor == 0.5 and decreasing):
                lr_factor = 0.1
                lr *= 0.2
                self.lr_current = lr
                print(f"The lr is {lr} from now!")

            if (self.server.time - self.last_tested >= self.log_period or
                    (self.server.time - self.last_tested >= 10 and self.server.time <= 100)):
                self.test()
                print(f"Real time: {time.time() - real_time}")
                real_time = time.time()

            interaction_group = random.sample(self.clients, self.GROUP_COUNT)
            server_SD = self.server.get_model_SD(quantized=True)

            for client in interaction_group:
                max_steps = self.LOCAL_STEP
                run_time, taken_steps = client.run_until(
                    lr * (1 / (1 - p) if self.server_averaging else 1),
                    self.server.time,
                    max_steps
                )
                client_dict = client.get_model_dictionary(quantized=True, mode=client_dictionary_mode)
                self.send_dict_to_server(client_dict)
                self.server.seen_local_steps += taken_steps
                self.server.aggregated_local_steps += taken_steps * (
                    1 - server_model_ratio_on_server
                ) / self.GROUP_COUNT
                self.total_transferred_bits += 2 * self.b

                client.average_with_server_SD(server_SD, server_model_ratio_on_client)
                client.time = self.server.time

            self.server.average_received_SDs(server_model_ratio=server_model_ratio_on_server)
            self.server.interaction_count += 1
            self.server.time += Server.server_interaction_time
            self.server.time += Trainer.server_waiting_time

        self.test()
        return self.history

    # ------------------------------------------------------------------
    # QuAFL-DA：延迟 / 步数感知版本（支持消融开关，修复显存问题）
    # ------------------------------------------------------------------
    def train_quantized_fl_da(self, lr, time_limit, decreasing):
        """
        延迟 / 步数感知版本的 QuAFL（支持消融）：
        - 维护：
            * client_local_steps[i]：累计本地步数
            * last_agg_time[i]：上一次被聚合时的 server.time
            * last_agg_steps[i]：上一次被聚合时该客户端的累计本地步数
        - importance_mode 控制重要性：
            * equal     : 1.0
            * staleness : 1 / (1 + alpha2 * r_s)
            * steps     : r_k
            * da        : r_k / (1 + alpha2 * r_s)
        """
        real_time = time.time()
        self.diverged = False

        self.lr_current = lr

        p = 1 / (self.GROUP_COUNT + 1)  # Server ratio in averaging
        print(self.client_averaging, self.server_averaging)
        server_model_ratio_on_client = p if self.client_averaging else 1
        server_model_ratio_on_server = p if self.server_averaging else 0
        client_dictionary_mode = "state"

        # ==== 延迟/步数感知超参（默认与你当前实现一致：*5） ====
        ref_steps = float(self.LOCAL_STEP) * float(self.ref_steps_mult)
        ref_staleness = float(Server.server_interaction_time) * float(self.ref_staleness_mult)

        # 每个客户端的累计本地步数 & 上次聚合信息
        client_local_steps = [0 for _ in range(self.client_count)]
        last_agg_time = [0.0 for _ in range(self.client_count)]
        last_agg_steps = [0 for _ in range(self.client_count)]

        self.test()
        lr_factor = 1

        # 打印一次消融设置，方便你对齐论文与日志
        print(f"[DA] importance_mode={self.importance_mode}, alpha_penalty(alpha2)={self.alpha2}, "
              f"ref_steps={ref_steps}, ref_staleness={ref_staleness}")

        while self.server.time < time_limit:
            # LR 调度（只更新 lr_current，不影响 lr_init 文件名）
            if (self.server.time > time_limit * 0.6 and lr_factor == 1 and decreasing):
                lr_factor = 0.5
                lr *= 0.5
                self.lr_current = lr
                print(f"[DA] The lr is {lr} from now!")
            elif (self.server.time > time_limit * 0.8 and lr_factor == 0.5 and decreasing):
                lr_factor = 0.1
                lr *= 0.2
                self.lr_current = lr
                print(f"[DA] The lr is {lr} from now!")

            # 日志 & 测试
            if (self.server.time - self.last_tested >= self.log_period or
                    (self.server.time - self.last_tested >= 10 and self.server.time <= 100)):
                self.test()
                print(f"[DA] Real time: {time.time() - real_time}")
                real_time = time.time()

            # 本轮参与交互的客户端
            interaction_group = random.sample(self.clients, self.GROUP_COUNT)
            server_SD = self.server.get_model_SD(quantized=True)

            # 当前轮聚合需要的信息
            client_states = []   # 存 CPU 上的 state_dict
            importances = []     # importance 标量
            indices = []         # client.index

            for client in interaction_group:
                max_steps = self.LOCAL_STEP
                run_time, taken_steps = client.run_until(
                    lr * (1 / (1 - p) if self.server_averaging else 1),
                    self.server.time,
                    max_steps
                )

                # 统计本地步数与通信量
                self.server.seen_local_steps += taken_steps
                self.server.aggregated_local_steps += taken_steps * (
                    1 - server_model_ratio_on_server
                ) / self.GROUP_COUNT
                self.total_transferred_bits += 2 * self.b

                idx = client.index
                client_local_steps[idx] += taken_steps

                # Δk & staleness
                delta_k = max(1, client_local_steps[idx] - last_agg_steps[idx])
                staleness = max(0.0, self.server.time - last_agg_time[idx])

                # 归一化
                r_k = min(float(delta_k) / float(ref_steps), 1.0) if ref_steps > 0 else 1.0
                r_s = min(float(staleness) / float(ref_staleness), 1.0) if ref_staleness > 0 else 0.0

                # ============================================================
                # ✅ 消融开关：importance_mode
                # ============================================================
                if self.importance_mode == "equal":
                    importance = 1.0
                elif self.importance_mode == "staleness":
                    importance = 1.0 / (1.0 + self.alpha2 * r_s)
                elif self.importance_mode == "steps":
                    importance = r_k
                else:  # "da"
                    importance = r_k / (1.0 + self.alpha2 * r_s)

                importances.append(float(importance))
                indices.append(idx)

                # 取当前客户端模型，并拷到 CPU，避免长时间持有 GPU Tensor
                raw_client_state = client.get_model_dictionary(
                    quantized=False,
                    mode=client_dictionary_mode
                )
                client_state_cpu = {
                    name: param.detach().cpu()
                    for name, param in raw_client_state.items()
                }
                client_states.append(client_state_cpu)

                # 量化上传只在统计通信量意义上保留接口（可以不要也行）
                q_client_dict = client.get_model_dictionary(
                    quantized=True,
                    mode=client_dictionary_mode
                )
                self.send_dict_to_server(q_client_dict)

                # 与 server 模型做一次 EMA 式混合
                client.average_with_server_SD(server_SD, server_model_ratio_on_client)
                client.time = self.server.time

            # ====== 在这里做“延迟/步数感知”的加权聚合 ======
            total_importance = sum(importances)
            if total_importance <= 0:
                norm_importances = [1.0 / len(importances) for _ in importances]
            else:
                norm_importances = [imp / total_importance for imp in importances]

            # 在 no_grad 中更新 server 模型，防止构建冗余计算图导致显存泄漏
            with torch.no_grad():
                server_state = self.server.model.state_dict()
                new_state = {}

                for name, param in server_state.items():
                    device = param.device
                    base_param = param

                    if self.server_averaging:
                        agg_param = (1.0 - server_model_ratio_on_server) * base_param
                        if len(client_states) > 0 and server_model_ratio_on_server > 0:
                            client_sum = None
                            for cs, w in zip(client_states, norm_importances):
                                cp = cs[name].to(device, non_blocking=True)
                                if client_sum is None:
                                    client_sum = w * cp
                                else:
                                    client_sum = client_sum + w * cp
                            agg_param = agg_param + server_model_ratio_on_server * client_sum
                    else:
                        if len(client_states) > 0:
                            client_sum = None
                            for cs, w in zip(client_states, norm_importances):
                                cp = cs[name].to(device, non_blocking=True)
                                if client_sum is None:
                                    client_sum = w * cp
                                else:
                                    client_sum = client_sum + w * cp
                            agg_param = client_sum
                        else:
                            agg_param = base_param

                    new_state[name] = agg_param

                self.server.model.load_state_dict(new_state)

                # DA 版本里，我们自己处理聚合，因此本轮用过的 received_dicts 可以直接清空
                self.server.received_dicts.clear()

            # 更新“上一次被聚合”的时间和步数
            for idx in indices:
                last_agg_time[idx] = self.server.time
                last_agg_steps[idx] = client_local_steps[idx]

            # 一个 server 交互结束
            self.server.interaction_count += 1
            self.server.time += Server.server_interaction_time
            self.server.time += Trainer.server_waiting_time

        self.test()
        return self.history

    # ------------------------------------------------------------------
    # FedAvg
    # ------------------------------------------------------------------
    def train_Fed_Avg(self, lr, time_limit, decreasing):
        self.diverged = False
        self.lr_current = lr

        self.test()
        lr_factor = 1

        while self.server.time < time_limit:
            if (self.server.time > time_limit * 0.6 and lr_factor == 1 and decreasing):
                lr_factor = 0.5
                lr *= 0.5
                self.lr_current = lr
                print(f"The lr is {lr} from now!")
            elif (self.server.time > time_limit * 0.8 and lr_factor == 0.5 and decreasing):
                lr_factor = 0.1
                lr *= 0.2
                self.lr_current = lr
                print(f"The lr is {lr} from now!")

            if (self.server.time - self.last_tested >= self.log_period or
                    (self.server.time - self.last_tested >= 10 and self.server.time <= 100)):
                self.test()

            server_SD = self.server.get_model_SD(quantized=True)
            interaction_group = random.sample(self.clients, self.GROUP_COUNT)
            run_times = []

            for client in interaction_group:
                client.load_SD(server_SD, quantized=True)
                run_time, taken_steps = client.take_step(self.LOCAL_STEP, lr, accumulate_grad=True)
                run_times.append(run_time)
                client_SD = client.get_and_zero_gradient_dict(quantized=True)
                self.send_dict_to_server(client_SD)
                self.server.seen_local_steps += taken_steps
                self.total_transferred_bits += 2 * self.b

            self.server.time += max(run_times)
            self.server.time += Server.server_interaction_time
            self.server.apply_received_GDs(lr=1)
            self.server.interaction_count += 1

        self.test()
        return self.history

    # ------------------------------------------------------------------
    # FedBuff
    # ------------------------------------------------------------------
    def train_FedBuff(self, lr, time_limit, decreasing):
        self.diverged = False
        self.lr_current = lr

        self.test()
        lr_factor = 1
        participations = [0] * self.client_count

        while self.server.time < time_limit:
            if (self.server.time > time_limit * 0.6 and lr_factor == 1 and decreasing):
                lr_factor = 0.5
                lr *= 0.5
                self.lr_current = lr
                print(f"The lr is {lr} from now!")
            elif (self.server.time > time_limit * 0.8 and lr_factor == 0.5 and decreasing):
                lr_factor = 0.1
                lr *= 0.2
                self.lr_current = lr
                print(f"The lr is {lr} from now!")

            if (self.server.time - self.last_tested >= self.log_period or
                    (self.server.time - self.last_tested >= 10 and self.server.time <= 100)):
                self.test()

            server_SD = self.server.get_model_SD(quantized=True)
            available_clients = [client for client in self.clients if client.unseen_steps < self.LOCAL_STEP]

            for client in available_clients:
                run_time, taken_steps = client.take_step(
                    self.LOCAL_STEP,
                    lr * self.GROUP_COUNT / self.client_count,
                    accumulate_grad=True
                )
                self.server.seen_local_steps += taken_steps

            sorted_arrived_clients = sorted(self.clients, key=lambda x: x.time)
            early_arrived_clients = sorted_arrived_clients[:self.GROUP_COUNT]

            for client in early_arrived_clients:
                self.server.time = max(self.server.time, client.time)
                participations[client.index] += 1
                grad_dict = client.get_and_zero_gradient_dict(quantized=True)
                self.server.aggregated_local_steps += client.unseen_steps / self.GROUP_COUNT
                client.unseen_steps = 0
                client.load_SD(server_SD, quantized=True)
                client.time = self.server.time
                self.send_dict_to_server(grad_dict)
                self.total_transferred_bits += 2 * self.b

            self.server.time += Server.server_interaction_time
            self.server.interaction_count += 1
            self.server.apply_received_GDs(lr=1)

        self.test()
        print(f"Participations: {participations}.")
        return self.history

    # ------------------------------------------------------------------
    # 测试 & 日志
    # ------------------------------------------------------------------
    def test(self):
        model = self.server.model
        result = evaluate_on_dataloader(model, self.dataset_name, self.test_loader)
        result['Time'] = float(self.server.time)
        result['Server steps'] = int(self.server.interaction_count)
        result['Local steps'] = int(self.server.seen_local_steps)
        result['Transferred bits'] = int(self.total_transferred_bits)
        result['Aggregated local steps'] = int(self.server.aggregated_local_steps)

        self.last_tested = self.server.time
        time_ = self.server.time
        loss, acc = result["Loss"], result["Accuracy"]
        result["Loss"], result["Accuracy"] = float(loss), float(acc)

        print(
            'Train: Step: {:5.0f} Val-Loss: {:.4f}  Val-Acc: {:.2f} Time: {:6.2f} Local Steps: {:5.0f}'.format(
                self.server.interaction_count, loss, acc, time_, self.server.seen_local_steps
            )
        )
        self.history.append(result)

        # 追加写入 csv：统一写入 ./log/
        import os

        def _fmt(x):
            try:
                if isinstance(x, str):
                    return x
                if x is None:
                    return "NA"
                return f"{float(x):g}"
            except Exception:
                return str(x)

        out_dir = "./log"
        os.makedirs(out_dir, exist_ok=True)

        algo_name = str(self.algorithm)
        dataset_name = self.dataset_name.replace(" ", "").lower()
        alpha_str = _fmt(self.alpha)        # 非异构为 1
        slow_str = _fmt(self.slow_ratio)
        lr_str = _fmt(self.lr_init)         # 固定用初始 lr

        # ✅ 把 importance_mode 也写进文件名，防止消融互相覆盖
        out_path = os.path.join(
            out_dir,
            f"{algo_name}_{dataset_name}_{alpha_str}_{slow_str}_{lr_str}_"
            f"pen{_fmt(self.alpha2)}_{self.importance_mode}_"
            f"{self.run_stamp}.csv"
        )

        df = pd.DataFrame([result])
        header = not os.path.exists(out_path)
        df.to_csv(out_path, mode="a", header=header, index=False)

    # ------------------------------------------------------------------
    def send_dict_to_server(self, client_dict):
        self.server.received_dicts.append(client_dict)

    def train(self, lr, time_limit, decreasing):
        # 只在第一次进入 train() 时设置 lr_init，后续 scheduler 改 lr 不影响文件名
        if self.lr_init is None:
            self.lr_init = lr
        self.lr_current = lr

        if self.algorithm == "quantized_fl":
            return self.train_quantized_fl(lr, time_limit, decreasing)
        # ✅ 兼容 algorithm = "quantized_fl_da" 或 "quantized_fl_da_xxx"（消融避免覆盖时常用）
        elif str(self.algorithm).startswith("quantized_fl_da"):
            return self.train_quantized_fl_da(lr, time_limit, decreasing)
        elif self.algorithm == "Fed_Avg":
            return self.train_Fed_Avg(lr, time_limit, decreasing)
        elif self.algorithm == "FedBuff":
            return self.train_FedBuff(lr, time_limit, decreasing)
