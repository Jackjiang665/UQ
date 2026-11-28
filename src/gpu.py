"""Resource inspection shared by the experiment runners."""
import csv
import subprocess
import time


def gpu_snapshot(gpu, cfg):
    def query(args):
        return subprocess.check_output(["nvidia-smi", *args, "--format=csv,noheader,nounits"], text=True).strip()
    gpus = list(csv.reader(query(["--query-gpu=index,uuid,memory.free,utilization.gpu"]).splitlines()))
    row = next(r for r in gpus if int(r[0]) == gpu)
    processes = list(csv.reader(query(["--query-compute-apps=gpu_uuid,pid,process_name,used_memory"]).splitlines()))
    active = [r for r in processes if r and r[0].strip() == row[1].strip()]
    known_idle = all(int(r[1]) in cfg["allowed_idle_context_pids"] and
        r[2].strip() == "/root/miniconda3/envs/sonic/bin/python" for r in active)
    context_mib = sum(int(r[3]) for r in active)
    return {"time": time.time(), "gpu_index": gpu, "gpu_uuid": row[1].strip(),
        "free_mib": int(row[2]), "utilization_percent": int(row[3]), "processes": active,
        "existing_context_mib": context_mib,
        "available": known_idle and context_mib <= cfg["max_existing_context_mib"] and
            int(row[2]) >= cfg["min_free_mib"] and int(row[3]) <= cfg["max_utilization_percent"]}
