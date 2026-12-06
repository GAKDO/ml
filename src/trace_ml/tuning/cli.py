"""`trace-ml tune split|search|final|args`: 재학습 전에 학습 인자를 자동으로 고른다.

    trace-ml tune search --data <타일 데이터셋> --base <best.pt> --out D:\\trace\\tune\\v004
    trace-ml tune final  --data <타일 데이터셋> --base <best.pt> --out D:\\trace\\tune\\v004 --model-version <이름>
    trace-ml tune args   --out D:\\trace\\tune\\v004      (자동 재학습 설정 trainArgs에 넣을 옵션)
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from ..training.evaluate import EvaluateError
from .search import DEFAULT_HOLDOUT, TrainEval, TuneError, make_holdout, search, yolo_train_eval


def add_parsers(sub: argparse._SubParsersAction) -> None:
    t = sub.add_parser("tune", help="Optuna로 학습 인자를 고른다(train 기기 일부로만 점수를 매김)")
    t.add_argument("command", choices=["split", "search", "final", "args"])
    t.add_argument("--out", type=Path, required=True, help="탐색 폴더(study.db·trials.csv·best.json)")
    t.add_argument("--data", type=Path, help="타일 데이터셋 폴더(예: ~/.cache/trace-ml/datasets/v004-tile640)")
    t.add_argument("--base", type=Path, help="시작 가중치(지금 모델과 같은 사전학습 best.pt)")
    t.add_argument("--holdout", nargs="+", default=list(DEFAULT_HOLDOUT), help="탐색용 검증으로 뗄 train 기기")
    t.add_argument("--trials", type=int, default=20, help="시도 수(첫 시도는 지금 모델 설정)")
    t.add_argument("--hours", type=float, help="이 시간이 지나면 새 시도를 시작하지 않음")
    t.add_argument("--epochs", type=int, default=30)
    t.add_argument("--patience", type=int, default=10)
    t.add_argument("--model-version", help="final 평가 결과에 남길 modelVersion(final에서 필수, retrain gate가 읽음)")


def _need(args: argparse.Namespace, *names: str) -> None:
    missing = [f"--{n}" for n in names if getattr(args, n) is None]
    if missing:
        raise TuneError(f"{args.command}에는 {', '.join(missing)}가 필요함")
    for n in names:
        if not getattr(args, n).exists():
            raise TuneError(f"없는 경로: {getattr(args, n)}")


def run(args: argparse.Namespace, train_eval: TrainEval | None = None) -> int:
    try:
        if args.command == "args":
            doc = json.loads((args.out / "best.json").read_text(encoding="utf-8"))
            print(" ".join(doc["best"]["trainArgs"]))
            return 0
        _need(args, "data", "base")
        if args.command == "final" and not args.model_version:
            # 버전이 비면 retrain gate가 후보를 거부하므로, 한 시간 가까이 학습하기 전에 멈춘다
            raise TuneError("final에는 --model-version이 필요함")
        split_dir = args.out / "holdout"
        if args.command == "split":
            s = make_holdout(args.data, split_dir, args.holdout)
            print(f"탐색용 검증 {', '.join(s.holdout)}: 타일 {s.val_tiles}개(흠집 {s.val_defect_tiles}) · 학습 {s.train_tiles}개")
            return 0
        fn = train_eval or yolo_train_eval(args.base, args.out / "runs", epochs=args.epochs, patience=args.patience)
        if args.command == "search":
            s = make_holdout(args.data, split_dir, args.holdout)
            meta = {"data": str(args.data), "base": str(args.base), "epochs": args.epochs, "patience": args.patience,
                    "score": "0.5 × 기기 면 균형 정확도 + 0.5 × 사진 F1 (탐색용 검증, conf 0.25)"}
            doc = search(s, args.out, fn, trials=args.trials, timeout=args.hours * 3600 if args.hours else None,
                         meta=meta)
            if doc is None:
                print("끝난 시도가 없음", file=sys.stderr)
                return 1
            b, base = doc["best"], doc.get("baseline")
            print(f"시도 {doc['trials']}번 · 가장 좋은 시도 {b['trial']} 점수 {b['score']}"
                  + (f" (지금 모델 설정 {base['score']})" if base else ""))
            print("학습 옵션: " + " ".join(b["trainArgs"]))
            return 0
        # final: 고른 인자로 train 전체를 학습하고, 탐색에 안 쓴 원래 val로 잰다
        doc = json.loads((args.out / "best.json").read_text(encoding="utf-8"))
        result = fn(doc["best"]["params"], args.data, "final")
        report = result.report
        report.model_version = args.model_version
        target = args.out / "eval-final.json"
        target.write_text(report.to_json(), encoding="utf-8")
        f, p = report.face, report.photo
        print(f"최종 학습 {result.epochs_run}에포크 {result.seconds}초 · {result.weights}")
        print(f"원래 val: 기기 면 TP {f['tp']} FP {f['fp']} FN {f['fn']} TN {f['tn']} · "
              f"사진 정밀도 {p['precision']} 재현율 {p['recall']}")
        print(f"결과: {target} (retrain gate --baseline <지금 모델 평가> --candidate {target})")
        return 0
    except (TuneError, EvaluateError, OSError, KeyError, ValueError) as exc:
        print(f"탐색 실패: {exc}", file=sys.stderr)
        return 1
