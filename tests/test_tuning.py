"""학습 인자 자동 탐색(trace-ml tune)을 GPU 없이 확인한다. 학습·평가는 가짜로 바꿔 끼운다."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import pytest
import yaml

from trace_ml.training.evaluate import evaluate
from trace_ml.tuning import cli as tune_cli
from trace_ml.tuning.search import (
    BASELINE,
    TrialResult,
    TuneError,
    make_holdout,
    merge_train_args,
    score,
    search,
    to_train_args,
)

pytest.importorskip("optuna")

# 기기 3대: MB02(흠집 면 있음), MB07(흠집 면 있음), MB10(깨끗)
TILES = {
    "MB02_BOT_L1_CAM1_01_x0_y0": "1 0.5 0.5 0.6 0.5 0.6 0.6\n", "MB02_TOP_L1_CAM1_01_x0_y0": "",
    "MB07_TOP_L1_CAM1_01_x0_y0": "1 0.5 0.5 0.6 0.5 0.6 0.6\n", "MB07_KB_L1_CAM1_01_x0_y0": "",
    "MB10_TOP_L1_CAM1_01_x0_y0": "", "MB10_BOT_L1_CAM1_01_x0_y0": "",
}


def tile_dataset(root: Path) -> Path:
    for split in ("train", "val"):
        (root / "images" / split).mkdir(parents=True)
        (root / "labels" / split).mkdir(parents=True)
    for stem, label in TILES.items():
        (root / "images" / "train" / f"{stem}.jpg").write_bytes(b"jpg")
        (root / "labels" / "train" / f"{stem}.txt").write_text(label, encoding="utf-8")
    # 원래 val(검증 기기): 탐색에 쓰이면 안 된다
    (root / "images" / "val" / "MB13_TOP_L1_CAM1_01_x0_y0.jpg").write_bytes(b"jpg")
    (root / "labels" / "val" / "MB13_TOP_L1_CAM1_01_x0_y0.txt").write_text("", encoding="utf-8")
    (root / "data.yaml").write_text(yaml.safe_dump({"path": str(root), "train": "images/train", "val": "images/val",
                                                    "names": {0: "scratch", 1: "dent"}}), encoding="utf-8")
    return root


def fake_train_eval(seen: list[tuple[dict[str, Any], Path]]):
    """mixup이 작을수록 잘 맞히는 가짜 학습. 받은 데이터 폴더의 val 라벨로 판정을 센다."""
    def run(params: dict[str, Any], data_root: Path, name: str) -> TrialResult:
        seen.append((params, data_root))
        labels = data_root / "labels" / "val"
        truth = {p.stem: [1] if p.read_text(encoding="utf-8").strip() else [] for p in labels.glob("*.txt")}
        good = params["mixup"] < 0.1
        preds = {t: [("dent", 0.9)] for t, c in truth.items() if c or not good}
        return TrialResult(evaluate(truth, preds, split="val", conf=0.25), Path(f"{name}.pt"), 3, 1.0)
    return run


# [상황] train 기기 중 MB07·MB10을 탐색용 검증으로 뗀다.
# [기대] 두 기기 타일만 val로 가고 원래 val(MB13)은 어디에도 들어가지 않는다. 같은 폴더를 다시 주면 그대로 쓴다.
def test_탐색용_검증은_train_기기만_떼어_내고_원래_val은_쓰지_않는다(tmp_path: Path):
    src = tile_dataset(tmp_path / "v004")
    s = make_holdout(src, tmp_path / "holdout", ["MB10", "MB07"])
    val = sorted(p.stem for p in (tmp_path / "holdout" / "labels" / "val").glob("*.txt"))
    train = sorted(p.stem for p in (tmp_path / "holdout" / "labels" / "train").glob("*.txt"))
    assert s.holdout == ("MB07", "MB10") and (s.val_tiles, s.train_tiles, s.val_defect_tiles) == (4, 2, 1)
    assert all(v.startswith(("MB07", "MB10")) for v in val) and all(t.startswith("MB02") for t in train)
    assert not any("MB13" in p.name for p in (tmp_path / "holdout").rglob("*"))
    assert yaml.safe_load((tmp_path / "holdout" / "data.yaml").read_text(encoding="utf-8"))["val"] == "images/val"
    assert make_holdout(src, tmp_path / "holdout", ["MB07", "MB10"]) == s
    with pytest.raises(TuneError, match="다른 원본"):
        make_holdout(src, tmp_path / "holdout", ["MB07"])


# [상황] train에 없는 기기를 주거나, 모든 기기를 떼어 내려 한다.
# [기대] 학습을 시작하기 전에 멈춘다.
def test_없는_기기나_모든_기기를_떼면_멈춘다(tmp_path: Path):
    src = tile_dataset(tmp_path / "v004")
    with pytest.raises(TuneError, match="train에 없는 기기"):
        make_holdout(src, tmp_path / "a", ["MB99"])
    with pytest.raises(TuneError, match="학습할 사진이 없음"):
        make_holdout(src, tmp_path / "b", ["MB02", "MB07", "MB10"])


# [상황] 흠집 면을 다 찾고 깨끗한 면도 다 맞힌 경우와, 모든 사진을 흠집이라고 한 경우.
# [기대] 앞은 1.0, 뒤는 면 균형 정확도 0.5와 사진 F1의 평균.
def test_점수는_면_균형_정확도와_사진_F1의_평균():
    truth = {"MB07_TOP_L1_CAM1_01": [1], "MB10_TOP_L1_CAM1_01": []}
    perfect = evaluate(truth, {"MB07_TOP_L1_CAM1_01": [("dent", 0.9)]}, split="val", conf=0.25)
    noisy = evaluate(truth, {t: [("dent", 0.9)] for t in truth}, split="val", conf=0.25)
    assert score(perfect) == 1.0
    assert score(noisy) == round(0.5 * 0.5 + 0.5 * (2 * 0.5 * 1.0 / 1.5), 4)


# [상황] 탐색이 고른 인자를 trace-ml train 옵션으로 바꾸고, 자동 재학습 trainArgs와 합친다.
# [기대] 전용 옵션(--optimizer·--lr0·--freeze·--cos-lr)과 --set으로 나뉘고, 겹치는 인자는 탐색 결과가 이긴다.
def test_고른_인자를_train_옵션으로_바꾸고_겹치면_탐색_결과가_이긴다(tmp_path: Path):
    params = {"optimizer": "AdamW", "lr0": 0.00123456, "freeze": 0, "cos_lr": True, "degrees": 3.0, "mosaic": 0.8}
    assert to_train_args(params) == ["--optimizer", "AdamW", "--lr0", "0.00123456", "--cos-lr",
                                     "--set", "degrees=3", "--set", "mosaic=0.8"]
    assert to_train_args({"optimizer": "auto", "freeze": 10}) == ["--freeze", "10"]
    best = tmp_path / "best.json"
    best.write_text(json.dumps({"best": {"params": params}}), encoding="utf-8")
    merged = merge_train_args(["--tile", "640", "--set", "degrees=15", "--set", "hsv_v=0.6", "--freeze", "5"], best)
    assert merged[:4] == ["--tile", "640", "--set", "hsv_v=0.6"]
    assert "degrees=15" not in merged and "--freeze" not in merged and "degrees=3" in merged


# [상황] 자동 재학습 trainArgs가 --opt=값 형식이고, 탐색은 optimizer auto·freeze 0을 골랐다.
# [기대] 등호로 붙인 옵션도 같은 인자로 보고 지우며, auto면 남은 --lr0도 지운다(남으면 train이 AdamW를 강제함).
def test_등호_옵션과_auto일_때의_lr0도_탐색_결과로_대체된다(tmp_path: Path):
    best = tmp_path / "best.json"
    best.write_text(json.dumps({"best": {"params": {"optimizer": "auto", "freeze": 0, "degrees": 3.0}}}),
                    encoding="utf-8")
    merged = merge_train_args(["--set=degrees=15", "--freeze=5", "--optimizer=SGD", "--lr0", "0.0005",
                               "--lr0=0.001", "--set=hsv_v=0.6"], best)
    assert merged == ["--set=hsv_v=0.6", "--set", "degrees=3"]


# [상황] 라벨에 맞는 사진이 없어 분할이 실패한 뒤 사진을 채워 다시 돌린다. 그 뒤 원본 라벨이 같은 경로에서 바뀐다.
# [기대] 실패는 아무 폴더도 남기지 않아 다음 실행이 되고, 원본이 바뀌면 옛 분할을 다시 쓰지 않는다.
def test_분할_실패는_흔적을_남기지_않고_원본이_바뀌면_옛_분할을_쓰지_않는다(tmp_path: Path):
    src = tile_dataset(tmp_path / "v004")
    img = src / "images" / "train" / "MB07_KB_L1_CAM1_01_x0_y0.jpg"
    img.unlink()
    with pytest.raises(TuneError, match="사진이 없음"):
        make_holdout(src, tmp_path / "holdout", ["MB07"])
    assert not (tmp_path / "holdout").exists() and not (tmp_path / "holdout.partial").exists()
    img.write_bytes(b"jpg")
    s = make_holdout(src, tmp_path / "holdout", ["MB07"])
    assert s.val_tiles == 2 and make_holdout(src, tmp_path / "holdout", ["MB07"]) == s
    (src / "labels" / "train" / "MB07_KB_L1_CAM1_01_x0_y0.txt").write_text("0 0.5 0.5 0.6 0.5 0.6 0.6\n",
                                                                          encoding="utf-8")
    with pytest.raises(TuneError, match="라벨이"):
        make_holdout(src, tmp_path / "holdout", ["MB07"])


# [상황] 가짜 학습으로 4번 탐색한다.
# [기대] 첫 시도는 지금 모델(v004) 설정이고, best.json·trials.csv가 남으며, 학습은 탐색용 검증 폴더로만 한다.
#        같은 명령을 다시 돌리면 이미 끝난 시도는 다시 하지 않는다.
def test_첫_시도는_지금_모델_설정이고_결과와_기록이_남는다(tmp_path: Path):
    src = tile_dataset(tmp_path / "v004")
    split = make_holdout(src, tmp_path / "tune" / "holdout", ["MB07", "MB10"])
    seen: list[tuple[dict[str, Any], Path]] = []
    doc = search(split, tmp_path / "tune", fake_train_eval(seen), trials=4, timeout=None, meta={"epochs": 3})
    assert seen[0][0] == BASELINE and {root for _, root in seen} == {split.root}
    assert doc is not None and doc["trials"] == 4 and doc["baseline"]["trial"] == 0
    assert doc["best"]["score"] >= doc["baseline"]["score"] and doc["holdout"] == ["MB07", "MB10"]
    assert doc["best"]["trainArgs"] == to_train_args(doc["best"]["params"])
    assert (tmp_path / "tune" / "trials.csv").read_text(encoding="utf-8-sig").count("\n") == 5
    search(split, tmp_path / "tune", fake_train_eval(seen), trials=4, timeout=None, meta={"epochs": 3})
    assert len(seen) == 4
    with pytest.raises(TuneError, match="탐색 조건이 다름"):
        search(split, tmp_path / "tune", fake_train_eval(seen), trials=6, timeout=None, meta={"epochs": 60})
    assert len(seen) == 4


# [상황] 탐색이 끝난 뒤 final을 돌린다.
# [기대] 고른 인자로 원래 데이터셋(원래 val 포함)을 학습하고, 게이트가 읽는 평가 JSON을 남긴다. args는 옵션 한 줄을 보인다.
def test_final은_원래_val로_재고_args는_옵션을_보인다(tmp_path: Path, capsys: pytest.CaptureFixture[str]):
    src = tile_dataset(tmp_path / "v004")
    base = tmp_path / "base.pt"
    base.write_bytes(b"pt")
    out = tmp_path / "tune"
    seen: list[tuple[dict[str, Any], Path]] = []
    ns = argparse.Namespace(command="search", out=out, data=src, base=base, holdout=["MB07", "MB10"], trials=3,
                            hours=None, epochs=3, patience=2, model_version=None)
    assert tune_cli.run(ns, fake_train_eval(seen)) == 0
    best = json.loads((out / "best.json").read_text(encoding="utf-8"))["best"]["params"]
    ns.command, ns.model_version = "final", "yolo11m-tuned"
    assert tune_cli.run(ns, fake_train_eval(seen)) == 0
    assert seen[-1] == (best, src)
    final = json.loads((out / "eval-final.json").read_text(encoding="utf-8"))
    assert final["model_version"] == "yolo11m-tuned" and {"photo", "face", "faces", "split"} <= set(final)
    ns.command = "args"
    capsys.readouterr()
    assert tune_cli.run(ns) == 0
    assert capsys.readouterr().out.strip() == " ".join(to_train_args(best))


# [상황] search에 --base를 빼먹는다.
# [기대] 학습을 시작하지 않고 1로 끝난다.
def test_필요한_경로가_없으면_멈춘다(tmp_path: Path):
    ns = argparse.Namespace(command="search", out=tmp_path, data=tmp_path, base=None, holdout=["MB07"], trials=1,
                            hours=None, epochs=1, patience=1, model_version=None)
    assert tune_cli.run(ns, lambda *a: pytest.fail("학습하면 안 됨")) == 1


# [상황] final에 --model-version을 빼먹는다.
# [기대] 학습 전에 1로 끝난다(버전이 비면 retrain gate가 후보를 거부하므로).
def test_final은_modelVersion이_없으면_학습하지_않는다(tmp_path: Path):
    base = tmp_path / "base.pt"
    base.write_bytes(b"pt")
    ns = argparse.Namespace(command="final", out=tmp_path, data=tmp_path, base=base, holdout=["MB07"], trials=1,
                            hours=None, epochs=1, patience=1, model_version=None)
    assert tune_cli.run(ns, lambda *a: pytest.fail("학습하면 안 됨")) == 1


# [상황] 조건을 study에 저장하기 전에 만든 탐색 폴더를 다른 에포크로 이어 가려 한다.
# [기대] 그때 남긴 best.json의 조건과 비교해 다르면 멈추고, 같으면 이어 간다. best.json도 없으면 멈춘다.
def test_조건을_저장하기_전_study는_best_json의_조건과_비교한다(tmp_path: Path):
    import optuna

    src = tile_dataset(tmp_path / "v004")
    split = make_holdout(src, tmp_path / "tune" / "holdout", ["MB07", "MB10"])
    seen: list[tuple[dict[str, Any], Path]] = []
    search(split, tmp_path / "tune", fake_train_eval(seen), trials=2, timeout=None, meta={"epochs": 30})
    storage = f"sqlite:///{(tmp_path / 'tune' / 'study.db').as_posix()}"
    optuna.delete_study(study_name="tune", storage=storage)  # 옛 study처럼 조건 없이 다시 만든다
    old = optuna.create_study(study_name="tune", storage=storage, direction="maximize")
    old.enqueue_trial(dict(BASELINE))
    old.optimize(lambda tr: 0.5, n_trials=1)
    with pytest.raises(TuneError, match="탐색 조건이 다름"):
        search(split, tmp_path / "tune", fake_train_eval(seen), trials=3, timeout=None, meta={"epochs": 60})
    search(split, tmp_path / "tune", fake_train_eval(seen), trials=2, timeout=None, meta={"epochs": 30})
    (tmp_path / "tune" / "best.json").unlink()
    optuna.delete_study(study_name="tune", storage=storage)
    optuna.create_study(study_name="tune", storage=storage, direction="maximize").optimize(lambda tr: 0.5, n_trials=1)
    with pytest.raises(TuneError, match="best.json 없음"):
        search(split, tmp_path / "tune", fake_train_eval(seen), trials=3, timeout=None, meta={"epochs": 30})
