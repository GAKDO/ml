"""학습 인자를 Optuna로 고른다.

원칙
- 게이트·대회 숫자에 쓰는 원래 val(검증 기기 3대)은 탐색에 한 번도 쓰지 않는다. 탐색은 train 기기 몇 대를 떼어 낸
  '탐색용 검증(holdout)'으로만 점수를 매긴다. 고른 설정으로 train 전체를 다시 학습한 뒤에야 원래 val로 잰다(final).
- 점수는 mAP가 아니라 부스가 내는 판정 단위(기기 면·사진)로 매긴다. evaluate와 같은 계산을 쓴다.
- 첫 시도는 지금 대회 모델(v004)의 설정이다. 그래서 탐색 결과가 기존 설정보다 나은지 같은 조건에서 바로 보인다.
"""

from __future__ import annotations

import csv
import hashlib
import json
import os
import shutil
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from ..training.evaluate import EvaluateError, Report, parse_tile

DEFAULT_HOLDOUT = ("MB07", "MB09", "MB10")  # 흠집 윗면·키보드·옆면, 깨끗한 기기가 고루 섞이게 고름
MANIFEST = "holdout.json"

# 지금 대회 모델 v004의 학습 인자(C:\Users\kim75\.cache\trace-ml\runs\20261108T162837Z\args.yaml)
BASELINE: dict[str, Any] = {
    "optimizer": "auto", "freeze": 0, "cos_lr": False, "weight_decay": 0.0005,
    "degrees": 15.0, "scale": 0.7, "hsv_v": 0.6, "flipud": 0.5, "mosaic": 1.0, "mixup": 0.15, "copy_paste": 0.3,
}


class TuneError(Exception):
    pass


@dataclass(frozen=True)
class HoldoutSplit:
    root: Path
    source: str
    holdout: tuple[str, ...]
    train_tiles: int
    val_tiles: int
    val_defect_tiles: int


@dataclass(frozen=True)
class TrialResult:
    report: Report
    weights: Path
    epochs_run: int
    seconds: float


# (인자, 데이터 폴더, 실행 이름) → 결과. 테스트에서는 GPU 없이 가짜로 바꿔 끼운다
TrainEval = Callable[[dict[str, Any], Path, str], TrialResult]


# ---------- 1. 탐색용 검증 나누기 ----------

def _device(stem: str) -> str:
    return parse_tile(stem)[1].split("_")[0]


def _fingerprint(src: Path, stems: Sequence[str]) -> str:
    """원본 train 라벨(이름·내용)과 data.yaml의 지문. 같은 경로에 데이터셋을 다시 만들면 달라진다."""
    h = hashlib.sha256((src / "data.yaml").read_bytes())
    for stem in stems:
        h.update(stem.encode("utf-8") + b"\0")
        h.update((src / "labels" / "train" / f"{stem}.txt").read_bytes() + b"\0")
    return h.hexdigest()


def make_holdout(src: Path, out: Path, holdout: Sequence[str]) -> HoldoutSplit:
    """src(타일 데이터셋)의 train을 기기 단위로 다시 나눈다. holdout 기기 → val, 나머지 → train. 원래 val은 안 씀.

    사진은 하드 링크(안 되면 복사)라 디스크를 거의 쓰지 않는다. 같은 out을 다시 주면 기록(holdout.json)의
    원본 경로·기기·원본 지문이 모두 같을 때만 그대로 쓴다. 분할은 임시 폴더에서 끝까지 만든 뒤 out으로 옮겨,
    중간에 실패해도 반쯤 만든 폴더가 다음 실행을 막지 않는다.
    """
    wanted = tuple(sorted(set(holdout)))
    if not wanted:
        raise TuneError("탐색용 검증 기기를 하나 이상 주세요")
    labels, images = src / "labels" / "train", src / "images" / "train"
    stems = sorted(p.stem for p in labels.glob("*.txt"))
    if not stems:
        raise TuneError(f"train 라벨이 없음: {labels}")
    manifest = out / MANIFEST
    if manifest.is_file():
        doc = json.loads(manifest.read_text(encoding="utf-8"))
        if doc["source"] != str(src) or tuple(doc["holdout"]) != wanted:
            raise TuneError(f"{out}은 다른 원본·기기로 만든 폴더: {doc['source']} {doc['holdout']}")
        # 지문이 없는 기록은 지문을 넣기 전(12/2)에 만든 것이라 비교할 수 없어 그대로 쓴다
        if "sourceFingerprint" in doc and doc["sourceFingerprint"] != _fingerprint(src, stems):
            raise TuneError(f"{src}의 라벨이 {out}을 만든 뒤 바뀜: 새 --out 폴더를 주세요")
        return HoldoutSplit(out, doc["source"], wanted, doc["trainTiles"], doc["valTiles"], doc["valDefectTiles"])
    if out.exists() and any(out.iterdir()):
        raise TuneError(f"비어 있지 않은 폴더라 쓰지 않음: {out}")
    devices = {_device(s) for s in stems}
    missing = [d for d in wanted if d not in devices]
    if missing:
        raise TuneError(f"train에 없는 기기: {', '.join(missing)} (있는 기기: {', '.join(sorted(devices))})")
    if devices <= set(wanted):
        raise TuneError("train 기기를 모두 떼어 내면 학습할 사진이 없음")
    no_image = [s for s in stems if not (images / f"{s}.jpg").is_file()]
    if no_image:
        raise TuneError(f"라벨에 맞는 사진이 없음 {len(no_image)}개: {images / (no_image[0] + '.jpg')} 등")
    names = yaml.safe_load((src / "data.yaml").read_text(encoding="utf-8"))["names"]
    tmp = out.with_name(out.name + ".partial")
    if tmp.exists():
        shutil.rmtree(tmp)
    counts = {"train": 0, "val": 0, "defect": 0}
    for split in ("train", "val"):
        (tmp / "images" / split).mkdir(parents=True, exist_ok=True)
        (tmp / "labels" / split).mkdir(parents=True, exist_ok=True)
    for stem in stems:
        split = "val" if _device(stem) in wanted else "train"
        img = images / f"{stem}.jpg"
        dest = tmp / "images" / split / img.name
        try:
            os.link(img, dest)
        except OSError:
            shutil.copy2(img, dest)
        text = (labels / f"{stem}.txt").read_text(encoding="utf-8")
        (tmp / "labels" / split / f"{stem}.txt").write_text(text, encoding="utf-8")
        counts[split] += 1
        counts["defect"] += split == "val" and bool(text.strip())
    (tmp / "data.yaml").write_text(yaml.safe_dump({"path": str(out), "train": "images/train", "val": "images/val",
                                                   "names": names}, allow_unicode=True), encoding="utf-8")
    (tmp / MANIFEST).write_text(json.dumps({"source": str(src), "holdout": list(wanted),
                                            "sourceFingerprint": _fingerprint(src, stems),
                                            "trainTiles": counts["train"], "valTiles": counts["val"],
                                            "valDefectTiles": counts["defect"]},
                                           ensure_ascii=False, indent=2), encoding="utf-8")
    if out.exists():
        out.rmdir()  # 위에서 비어 있음을 확인함
    tmp.rename(out)
    return HoldoutSplit(out, str(src), wanted, counts["train"], counts["val"], counts["defect"])


# ---------- 2. 탐색 공간과 점수 ----------

def suggest(trial: Any) -> dict[str, Any]:
    """한 시도의 학습 인자. ultralytics train 인자 이름 그대로다."""
    p: dict[str, Any] = {"optimizer": trial.suggest_categorical("optimizer", ["auto", "SGD", "AdamW"])}
    if p["optimizer"] != "auto":  # auto는 lr0를 무시하고 스스로 고른다
        p["lr0"] = trial.suggest_float("lr0", 1e-4, 2e-2, log=True)
    p["freeze"] = trial.suggest_categorical("freeze", [0, 5, 10])
    p["cos_lr"] = trial.suggest_categorical("cos_lr", [False, True])
    p["weight_decay"] = trial.suggest_float("weight_decay", 1e-4, 1e-3, log=True)
    p["degrees"] = trial.suggest_float("degrees", 0.0, 20.0)
    p["scale"] = trial.suggest_float("scale", 0.3, 0.8)
    p["hsv_v"] = trial.suggest_float("hsv_v", 0.2, 0.7)
    p["flipud"] = trial.suggest_float("flipud", 0.0, 0.5)
    p["mosaic"] = trial.suggest_float("mosaic", 0.5, 1.0)
    p["mixup"] = trial.suggest_float("mixup", 0.0, 0.3)
    p["copy_paste"] = trial.suggest_float("copy_paste", 0.0, 0.5)
    return p


def score(report: Report) -> float:
    """0~1. 기기 면 균형 정확도(흠집 면을 찾은 비율과 깨끗한 면을 깨끗하다고 본 비율의 평균)와 사진 F1의 평균.

    면 판정은 부스가 실제로 내는 답이고, 사진 F1은 면 수가 적어 생기는 동점을 가른다.
    """
    f, p = report.face, report.photo
    parts = [f["tp"] / (f["tp"] + f["fn"])] if f["tp"] + f["fn"] else []
    parts += [f["tn"] / (f["tn"] + f["fp"])] if f["tn"] + f["fp"] else []
    if not parts:
        raise EvaluateError("기기 면이 하나도 없음")
    prec, rec = p["precision"] or 0.0, p["recall"] or 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    return round(0.5 * sum(parts) / len(parts) + 0.5 * f1, 4)


def to_train_args(params: dict[str, Any]) -> list[str]:
    """고른 인자 → `trace-ml train` 옵션(자동 재학습 설정 trainArgs에 그대로 넣을 수 있음)."""
    args: list[str] = []
    for key, value in params.items():
        if key == "freeze":
            args += ["--freeze", str(value)] if value else []
        elif key == "optimizer":
            args += [] if value == "auto" else ["--optimizer", str(value)]
        elif key == "lr0":
            args += ["--lr0", f"{value:.6g}"]
        elif key == "cos_lr":
            args += ["--cos-lr"] if value else []
        else:
            args += ["--set", f"{key}={value:.4g}" if isinstance(value, float) else f"{key}={value}"]
    return args


def _option_keys(args: list[str]) -> list[tuple[str, list[str]]]:
    """옵션 목록을 (키, 토큰들)로 묶는다. --set k=v·--set=k=v의 키는 k, 나머지는 옵션 이름(--lr0=0.001도 --lr0)."""
    groups: list[tuple[str, list[str]]] = []
    i = 0
    while i < len(args):
        tok = args[i]
        if tok.startswith("--") and "=" in tok:  # 값을 등호로 붙인 토큰 하나
            name, _, value = tok.partition("=")
            groups.append((value.partition("=")[0] if name == "--set" else name, [tok]))
            i += 1
            continue
        has_value = i + 1 < len(args) and not args[i + 1].startswith("--")
        toks = args[i:i + 2] if has_value else [tok]
        key = toks[1].partition("=")[0] if tok == "--set" and has_value else tok
        groups.append((key, toks))
        i += len(toks)
    return groups


_FLAG_TO_KEY = {"--freeze": "freeze", "--optimizer": "optimizer", "--lr0": "lr0", "--cos-lr": "cos_lr"}


def merge_train_args(base: list[str], best_json: Path) -> list[str]:
    """자동 재학습 trainArgs에 탐색 결과를 덮어쓴다. 같은 인자는 탐색 결과가 이긴다(--set 중복은 train이 거부하므로)."""
    doc = json.loads(best_json.read_text(encoding="utf-8"))
    params: dict[str, Any] = doc["best"]["params"]
    tuned = to_train_args(params)
    keys = set(params) | {_FLAG_TO_KEY.get(k, k) for k, _ in _option_keys(tuned)}
    if "optimizer" in params:
        keys.add("lr0")  # auto를 고르면 lr0가 없다. 남은 lr0는 train이 AdamW를 강제하게 만든다
    kept = [t for k, toks in _option_keys(base) if _FLAG_TO_KEY.get(k, k) not in keys for t in toks]
    return kept + tuned


# ---------- 3. 탐색 ----------

def _row(t: Any) -> dict[str, Any]:
    return {"trial": t.number, "state": t.state.name, "score": t.value, **t.user_attrs.get("summary", {}),
            "params": json.dumps(t.user_attrs.get("params", t.params), ensure_ascii=False)}


def write_outputs(study: Any, out: Path, meta: dict[str, Any]) -> dict[str, Any] | None:
    """trials.csv(모든 시도)와 best.json(가장 좋은 시도). 시도가 끝날 때마다 다시 쓴다."""
    rows = [_row(t) for t in study.trials]
    if rows:
        keys = list(dict.fromkeys(k for r in rows for k in r))
        with (out / "trials.csv").open("w", encoding="utf-8-sig", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=keys)
            w.writeheader()
            w.writerows(rows)
    done = [t for t in study.trials if t.state.name == "COMPLETE"]
    if not done:
        return None
    best = max(done, key=lambda t: t.value)
    baseline = next((t for t in done if t.user_attrs.get("baseline")), None)
    doc = {**meta, "trials": len(done), "best": {"trial": best.number, "score": best.value,
                                                 "params": best.user_attrs["params"],
                                                 "trainArgs": to_train_args(best.user_attrs["params"]),
                                                 **best.user_attrs["summary"]},
           "baseline": None if baseline is None else {"trial": baseline.number, "score": baseline.value,
                                                      **baseline.user_attrs["summary"]}}
    (out / "best.json").write_text(json.dumps(doc, ensure_ascii=False, indent=2), encoding="utf-8")
    return doc


def summary(result: TrialResult) -> dict[str, Any]:
    f, p = result.report.face, result.report.photo
    return {"faceTP": f["tp"], "faceFP": f["fp"], "faceFN": f["fn"], "faceTN": f["tn"],
            "photoPrecision": p["precision"], "photoRecall": p["recall"],
            "epochs": result.epochs_run, "seconds": result.seconds, "weights": str(result.weights)}


def search(split: HoldoutSplit, out: Path, train_eval: TrainEval, *, trials: int, timeout: float | None,
           meta: dict[str, Any], with_baseline: bool = True) -> dict[str, Any] | None:
    """Optuna TPE로 trials번(또는 timeout초까지) 학습·평가한다. study.db에 남아 끊겨도 같은 명령으로 이어 간다."""
    try:
        import optuna
    except ImportError as exc:
        raise TuneError('optuna가 없음: python -m pip install -e ".[train,tune]"') from exc
    out.mkdir(parents=True, exist_ok=True)
    study = optuna.create_study(study_name="tune", storage=f"sqlite:///{(out / 'study.db').as_posix()}",
                                direction="maximize", sampler=optuna.samplers.TPESampler(seed=0),
                                load_if_exists=True)
    meta = {**meta, "holdout": list(split.holdout), "holdoutData": str(split.root)}
    # 점수는 같은 조건끼리만 비교할 수 있다. 조건이 다르면 같은 study를 이어 쓰지 않는다
    conditions = {k: meta.get(k) for k in ("data", "base", "epochs", "patience", "holdout")}
    saved = study.user_attrs.get("conditions")
    if saved is None and study.trials:
        # 조건을 study에 저장하기 전(12/2)에 만든 study: 그때 함께 남긴 best.json의 조건과 비교한다
        best_json = out / "best.json"
        if not best_json.is_file():
            raise TuneError(f"{out}의 기존 탐색 조건을 알 수 없음(best.json 없음): 새 --out 폴더를 주세요")
        old = json.loads(best_json.read_text(encoding="utf-8"))
        saved = {k: old.get(k) for k in conditions}
    if saved is None:
        study.set_user_attr("conditions", conditions)
    elif saved != conditions:
        raise TuneError(f"{out}의 탐색 조건이 다름(저장 {saved}, 지금 {conditions}): 새 --out 폴더를 주세요")
    else:
        study.set_user_attr("conditions", conditions)
    if with_baseline and not study.trials:
        study.enqueue_trial({k: v for k, v in BASELINE.items()}, user_attrs={"baseline": True})

    def objective(trial: Any) -> float:
        params = suggest(trial)
        result = train_eval(params, split.root, f"trial{trial.number:03d}")
        trial.set_user_attr("params", params)
        trial.set_user_attr("summary", summary(result))
        return score(result.report)

    left = max(0, trials - len([t for t in study.trials if t.state.name in ("COMPLETE", "FAIL")]))
    study.optimize(objective, n_trials=left, timeout=timeout, catch=(RuntimeError, EvaluateError),
                   callbacks=[lambda s, _t: write_outputs(s, out, meta)])
    return write_outputs(study, out, meta)


# ---------- 4. ultralytics (집 PC GPU) ----------

def yolo_train_eval(base: Path, workdir: Path, *, epochs: int, patience: int,
                    conf: float = 0.25) -> TrainEval:  # pragma: no cover - GPU·ultralytics가 있는 집 PC에서만
    def run(params: dict[str, Any], data_root: Path, name: str) -> TrialResult:
        import gc

        import torch
        from ultralytics import YOLO

        from ..training.evaluate import run_evaluate
        start = time.monotonic()
        model = YOLO(str(base))
        model.train(data=str(data_root / "data.yaml"), epochs=epochs, patience=patience, imgsz=640, batch=-1,
                    project=str(workdir), name=name, exist_ok=False, seed=0, deterministic=True, plots=False,
                    verbose=False, **params)
        best, ran = Path(model.trainer.best), int(model.trainer.epoch) + 1
        del model
        gc.collect()
        torch.cuda.empty_cache()
        report = run_evaluate(best, data_root, split="val", conf=conf)
        return TrialResult(report, best, ran, round(time.monotonic() - start, 1))

    return run
