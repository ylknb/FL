from quantizer import *
from server import *
from client import *
from dataset_manager import *
from model_manager import *
from trainer import *
from math import log2
import torch
import time
import os
import pandas as pd


def run(setups, dataset_name, log_period, **kwargs):
    """
    kwargs 支持：
        - count: 客户端数量（必需）
        - slow_client_ratio
        - decreasing
        - model
        - non_iid: bool，是否启用 Dirichlet non-IID
        - non_iid_alpha: float，Dirichlet α
    """
    trainers = []
    logs = {}
    for case in setups:
        logs[case] = {}
    Trainer.SLOW_CLIENTS_RATIO = kwargs.get("slow_client_ratio", 0.3)
    print(f"Slow client ratio is {Trainer.SLOW_CLIENTS_RATIO}.")
    decreasing = kwargs.get('decreasing', False)
    print(f"Setups run with {'decreasing' if decreasing else 'constant'} lr.")

    # === 新增：从 kwargs 里把 non_iid / non_iid_alpha 透传到 get_datasets ===
    non_iid = kwargs.get("non_iid", False)
    non_iid_alpha = kwargs.get("non_iid_alpha", 0.3)
    client_count_global = kwargs.get("count", None)

    train_sets_list, test_set = get_datasets(
        dataset_name,
        non_iid=non_iid,
        non_iid_alpha=non_iid_alpha,
        count=client_count_global
    )

    initial_model = kwargs.get("model", get_model(dataset_name))
    for case in setups:
        torch.cuda.empty_cache()
        print(f"--- {str(case)} ---")
        start = time.time()

        # Setting run parameters
        case_params = setups[case]
        algorithm = case_params['algorithm']
        client_count = case_params['client count']
        local_step = case_params['local step']
        group_count = case_params['group count']
        time_limit = case_params['time_limit']
        lr = case_params['lr']
        gpu_ids = case_params['gpu_ids']

        if 'swt' in case_params.keys():
            Trainer.server_waiting_time = case_params['swt']
        if 'sit' in case_params.keys():
            Server.server_interaction_time = case_params['sit']

        server_averaging = case_params['server_averaging'] if 'server_averaging' in case_params.keys() else True
        client_averaging = case_params['client_averaging'] if 'client_averaging' in case_params.keys() else True

        quantization_params = case_params["quantizer"]
        if quantization_params['method'] == 'identity':
            bits = 32
        elif quantization_params['method'] == 'lattice':
            bits = quantization_params['quant_q']
        elif quantization_params['method'] == 'qsgd':
            bits = int(log2(quantization_params['k']))
        else:
            bits = 32  # 兜底

        quantizer = get_quantizer(**quantization_params)

        # 供日志命名用：如果是 IID，alpha 记为 "iid"（你也可以改成 0 或 "NA"）
        alpha_for_log = non_iid_alpha if non_iid else "iid"

        trainer = Trainer(
            algorithm=algorithm,
            dataset_name=dataset_name,
            client_count=client_count,
            train_sets_list=train_sets_list,
            test_set=test_set,
            local_step=local_step,
            group_count=group_count,
            quantizer=quantizer,
            initial_model=initial_model,
            log_period=log_period,
            gpu_ids=gpu_ids,
            server_averaging=server_averaging,
            client_averaging=client_averaging,
            bits=bits,

            # ===== 新增：给 Trainer.test() 的命名用 =====
            alpha=alpha_for_log,
            slow_clients_ratio=Trainer.SLOW_CLIENTS_RATIO,
        )


        history = trainer.train(lr=lr, time_limit=time_limit, decreasing=decreasing)

        for key in history[0].keys():
            logs[case][key] = [x[key] for x in history]
        end = time.time()
        print(f"Finished in {end - start}")

        # 顺带在这里也可以保存一份全程 nohup_log（你之前已经在 trainer.test 里按 step 写 csv 了，这里可选）
        out_dir = os.path.join("logs_quafl", dataset_name.replace(" ", "_"))
        os.makedirs(out_dir, exist_ok=True)
        out_path = os.path.join(out_dir, f"{case}.csv")
        df = pd.DataFrame(history)
        df.to_csv(out_path, index=False)
        print(f"[INFO] Saved log for {case} to: {out_path}")

    return logs, trainers
