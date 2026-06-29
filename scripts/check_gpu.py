from __future__ import annotations

import importlib
import json
import platform
import sys
import traceback
from dataclasses import asdict, dataclass
from typing import Any


@dataclass
class CheckResult:
    name: str
    installed: bool
    version: str | None = None
    available: bool | None = None
    details: dict[str, Any] | None = None
    error: str | None = None


def import_version(module_name: str, package_name: str | None = None) -> CheckResult:
    package_name = package_name or module_name
    try:
        module = importlib.import_module(module_name)
        version = getattr(module, "__version__", None)
        return CheckResult(name=package_name, installed=True, version=version)
    except Exception as exc:
        return CheckResult(
            name=package_name,
            installed=False,
            error=f"{type(exc).__name__}: {exc}",
        )


def check_torch() -> CheckResult:
    result = import_version("torch")
    if not result.installed:
        return result

    import torch

    details: dict[str, Any] = {
        "cuda_is_available": bool(torch.cuda.is_available()),
        "cuda_device_count": int(torch.cuda.device_count()),
        "torch_cuda_version": torch.version.cuda,
        "cudnn_version": torch.backends.cudnn.version(),
    }

    if torch.cuda.is_available():
        devices = []
        for device_id in range(torch.cuda.device_count()):
            props = torch.cuda.get_device_properties(device_id)
            devices.append(
                {
                    "id": device_id,
                    "name": props.name,
                    "total_vram_gb": round(props.total_memory / (1024**3), 3),
                    "capability": f"{props.major}.{props.minor}",
                }
            )
        details["devices"] = devices
        result.available = True
    else:
        result.available = False
        details["cuda_install_hint"] = (
            "CUDA is not available to PyTorch. Install a CUDA-enabled PyTorch wheel, "
            "for example: pip install torch torchvision torchaudio "
            "--index-url https://download.pytorch.org/whl/cu121"
        )

    result.details = details
    return result


def check_lightgbm_gpu() -> CheckResult:
    result = import_version("lightgbm")
    if not result.installed:
        return result

    try:
        import lightgbm as lgb
        import numpy as np

        x = np.array([[0.0, 1.0], [1.0, 0.0], [0.9, 0.1], [0.1, 0.9]], dtype=np.float32)
        y = np.array([0, 1, 1, 0], dtype=np.int32)
        dtrain = lgb.Dataset(x, label=y)
        params = {
            "objective": "binary",
            "metric": "binary_logloss",
            "device_type": "gpu",
            "verbosity": -1,
            "num_leaves": 3,
            "min_data_in_leaf": 1,
            "force_col_wise": True,
        }
        lgb.train(params, dtrain, num_boost_round=1)
        result.available = True
        result.details = {"gpu_smoke_test": "passed"}
    except Exception as exc:
        result.available = False
        result.error = f"{type(exc).__name__}: {exc}"
        result.details = {"gpu_smoke_test": "failed"}
    return result


def check_catboost_gpu() -> CheckResult:
    result = import_version("catboost")
    if not result.installed:
        return result

    try:
        from catboost import CatBoostClassifier
        import numpy as np

        x = np.array([[0.0, 1.0], [1.0, 0.0], [0.9, 0.1], [0.1, 0.9]], dtype=np.float32)
        y = np.array([0, 1, 1, 0], dtype=np.int32)
        model = CatBoostClassifier(
            iterations=1,
            depth=2,
            learning_rate=0.1,
            loss_function="Logloss",
            task_type="GPU",
            devices="0",
            verbose=False,
            allow_writing_files=False,
        )
        model.fit(x, y)
        result.available = True
        result.details = {"gpu_smoke_test": "passed"}
    except Exception as exc:
        result.available = False
        result.error = f"{type(exc).__name__}: {exc}"
        result.details = {"gpu_smoke_test": "failed"}
    return result


def check_xgboost_gpu() -> CheckResult:
    result = import_version("xgboost")
    if not result.installed:
        return result

    try:
        import numpy as np
        import xgboost as xgb

        x = np.array([[0.0, 1.0], [1.0, 0.0], [0.9, 0.1], [0.1, 0.9]], dtype=np.float32)
        y = np.array([0, 1, 1, 0], dtype=np.int32)
        dtrain = xgb.DMatrix(x, label=y)
        params = {
            "objective": "binary:logistic",
            "eval_metric": "logloss",
            "tree_method": "hist",
            "device": "cuda",
            "max_depth": 2,
            "eta": 0.1,
        }
        xgb.train(params, dtrain, num_boost_round=1)
        result.available = True
        result.details = {"gpu_smoke_test": "passed"}
    except Exception as exc:
        result.available = False
        result.error = f"{type(exc).__name__}: {exc}"
        result.details = {"gpu_smoke_test": "failed"}
    return result


def main() -> int:
    checks = [
        check_torch(),
        import_version("transformers"),
        import_version("sentence_transformers", "sentence-transformers"),
        check_lightgbm_gpu(),
        check_catboost_gpu(),
        check_xgboost_gpu(),
    ]

    payload = {
        "python": {
            "version": sys.version.replace("\n", " "),
            "executable": sys.executable,
            "platform": platform.platform(),
        },
        "checks": [asdict(check) for check in checks],
    }

    print(json.dumps(payload, indent=2, ensure_ascii=False))

    torch_check = next(check for check in checks if check.name == "torch")
    if torch_check.installed and torch_check.available is False:
        print(
            "\nERROR: torch.cuda.is_available() is False. Do not start transformer "
            "training or large embedding extraction on CPU. Install a CUDA-enabled "
            "PyTorch build, for example:\n"
            "pip install torch torchvision torchaudio --index-url "
            "https://download.pytorch.org/whl/cu121",
            file=sys.stderr,
        )
        return 2

    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        raise
    except Exception:
        traceback.print_exc()
        raise
