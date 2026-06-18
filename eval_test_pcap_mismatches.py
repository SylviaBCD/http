#!/usr/bin/env python3
"""
对 raw_pcap/test_pcap 下的 PCAP 跑已保存模型，结果写入 CSV。

两种任务（--task）：
  inference（默认）
    适用于「混合流量、不知道真标签」的测试包：不要求 benign/malware 目录结构，
    按模型输出记录预测类别、置信度、五元组、HTTP 报头、请求负载十六进制预览。
    误报/漏报无法计算（没有 ground truth）。

  mismatch
    适用于带路径标签的数据（与训练一致：.../benign/...、.../malware/<家族>/...），
    终端仍打印完整评估指标；CSV 只写入预测错误的样本：
    FP（真良性被判恶意）和 FN（真恶意被判良性）。
    如果没有 FP/FN，不生成 CSV 数据，并会删除同名旧 CSV，避免误读历史结果。

用法示例：
  python eval_test_pcap_mismatches.py --task inference --mode binary \\
    --model_pt models/binary_model.pt --test_dir raw_pcap/test_pcap \\
    --out_csv results/test_infer_binary.csv

  python eval_test_pcap_mismatches.py --task inference --mode multiclass \\
    --model_pt models/multiclass_model.pt --out_csv results/test_infer_mc.csv

  python eval_test_pcap_mismatches.py --task mismatch --mode binary \\
    --model_pt models/binary_model.pt --test_dir raw_pcap/test_pcap \\
    --out_csv results/binary_mismatches.csv
"""

from __future__ import annotations

import argparse
import csv
import glob
import json
import os
import sys
from typing import Any, Dict, List, Tuple

import numpy as np
import torch

import collections

from labeling import infer_labels_from_path, infer_window_label

from test_inference_multiclass import (
    MIN_TX_WIN,
    STRIDE_SECS,
    WINDOW_SECS,
    extract_features_from_transactions,
    parse_pcap,
    predict_proba_ensemble,
    predict_ensemble,
    _transactions_to_windows,
)


def _hex_preview(raw: bytes, max_bytes: int = 512) -> str:
    if not raw:
        return ""
    return raw[:max_bytes].hex()


def _headers_str(headers: Any, max_len: int = 8000) -> str:
    if not headers:
        return ""
    try:
        s = json.dumps(headers, ensure_ascii=False, sort_keys=True)
    except TypeError:
        s = str(headers)
    if len(s) > max_len:
        return s[: max_len - 3] + "..."
    return s


def _ensure_dir(path: str) -> None:
    d = os.path.dirname(path)
    if d:
        os.makedirs(d, exist_ok=True)


def _print_binary_mismatch_metrics(y_true: List[int], y_pred: List[int]) -> None:
    """基于样本级真值/预测，打印二分类混淆矩阵与 FPR/FNR 等。"""
    if not y_true:
        print("[WARN] 无二分类样本，无法计算指标。")
        return
    from evaluation import confusion_matrix, format_confusion_matrix, per_class_metrics_from_cm

    cm = confusion_matrix(y_true, y_pred, 2)
    m = per_class_metrics_from_cm(cm)
    tn, fp, fn, tp = int(cm[0, 0]), int(cm[0, 1]), int(cm[1, 0]), int(cm[1, 1])
    n = tp + tn + fp + fn
    denom_ben = fp + tn
    denom_mal = fn + tp
    fpr_s = f"{fp / denom_ben:.4f}" if denom_ben > 0 else "N/A（集中无良性样本）"
    fnr_s = f"{fn / denom_mal:.4f}" if denom_mal > 0 else "N/A（集中无恶意样本）"
    tpr_s = f"{tp / denom_mal:.4f}" if denom_mal > 0 else "N/A"
    tnr_s = f"{tn / denom_ben:.4f}" if denom_ben > 0 else "N/A"
    ben_p, ben_r, ben_f1 = m["per_class"][0]["precision"], m["per_class"][0]["recall"], m["per_class"][0]["f1"]
    mal_p, mal_r, mal_f1 = m["per_class"][1]["precision"], m["per_class"][1]["recall"], m["per_class"][1]["f1"]

    print("\n" + "=" * 62)
    print(" 二分类测试集指标（路径真值 --task mismatch，按「样本」统计）")
    print("=" * 62)
    print(f"  样本总数 N = {n}")
    print(f"  TN={tn}  FP={fp}  FN={fn}  TP={tp}")
    print("\n  混淆矩阵（行=真值，列=预测）")
    print(format_confusion_matrix(cm, ["benign(0)", "malicious(1)"]))
    print(f"\n  整体准确率 Accuracy = {m['accuracy']:.4f}")
    print(f"  误报率 FPR（真良性中被判恶意）= FP/(FP+TN) = {fpr_s}")
    print(f"  漏报率 FNR（真恶意中被判良性）= FN/(FN+TP) = {fnr_s}")
    print(f"  恶意检出率 TPR / Recall_mal = {tpr_s}")
    print(f"  良性特异度 TNR / Specificity = {tnr_s}")
    print("\n  【良性】Precision / Recall / F1 = "
          f"{ben_p:.4f} / {ben_r:.4f} / {ben_f1:.4f}")
    print("  【恶意】Precision / Recall / F1 = "
          f"{mal_p:.4f} / {mal_r:.4f} / {mal_f1:.4f}")
    print(f"\n  Macro-F1 = {m['macro']['f1']:.4f}  |  Weighted-F1 = {m['weighted']['f1']:.4f}")
    print("=" * 62 + "\n")


def _print_multiclass_mismatch_metrics(
    y_true: List[int], y_pred: List[int], class_names: List[str], skipped_label: int
) -> None:
    if not y_true:
        print("[WARN] 无多分类窗口样本，无法计算指标。")
        return
    from sklearn.metrics import accuracy_score, classification_report, f1_score

    labels = list(range(len(class_names)))
    acc = accuracy_score(y_true, y_pred)
    mf1 = f1_score(y_true, y_pred, average="macro", labels=labels, zero_division=0)
    wf1 = f1_score(y_true, y_pred, average="weighted", labels=labels, zero_division=0)

    print("\n" + "=" * 62)
    print(" 多分类测试集指标（路径真值 --task mismatch，按「时间窗口」统计）")
    print("=" * 62)
    print(f"  窗口总数 = {len(y_true)}")
    if skipped_label:
        print(f"  [注意] 有 {skipped_label} 个窗口因真值类别不在模型类别表中被跳过")
    print(f"  准确率 Accuracy = {acc:.4f}")
    print(f"  Macro-F1 = {mf1:.4f}  |  Weighted-F1 = {wf1:.4f}")
    print("\n  classification_report（行 support 为真值中该类的窗口数）:\n")
    print(
        classification_report(
            y_true,
            y_pred,
            labels=labels,
            target_names=class_names,
            digits=4,
            zero_division=0,
        )
    )
    print("=" * 62 + "\n")


def _print_binary_inference_summary(pred_list: List[int]) -> None:
    if not pred_list:
        print("[INFO] 二分类 inference：无样本。")
        return
    c = collections.Counter(pred_list)
    print("\n" + "=" * 62)
    print(" 二分类推理摘要（--task inference，无路径真值）")
    print("=" * 62)
    print(f"  样本数 = {len(pred_list)}")
    print(f"  判为良性 pred=0: {c.get(0, 0)}")
    print(f"  判为恶意 pred=1: {c.get(1, 0)}")
    print("=" * 62 + "\n")


def _print_multiclass_inference_summary(pred_names: List[str]) -> None:
    if not pred_names:
        print("[INFO] 多分类 inference：无窗口。")
        return
    c = collections.Counter(pred_names)
    print("\n" + "=" * 62)
    print(" 多分类推理摘要（--task inference，无路径真值）")
    print("=" * 62)
    print(f"  窗口数 = {len(pred_names)}")
    for name, cnt in c.most_common():
        print(f"    {name:20s}  {cnt:6d}")
    print("=" * 62 + "\n")


def _time_union_txs_binary(
    host_txs: List[dict], t0: float, stride: float, time_window: float, i: int, n_graphs: int
) -> List[dict]:
    t_lo = t0 + i * stride
    t_hi = t0 + (i + n_graphs - 1) * stride + time_window
    out = [t for t in host_txs if t_lo <= float(t.get("timestamp", 0.0)) < t_hi]
    out.sort(key=lambda t: float(t.get("timestamp", 0.0)))
    return out if out else host_txs


def build_unlabeled_binary_dataset(
    builder,
    base_dir: str,
    parse_limit: int,
    include_pcapng: bool,
    time_window: float = 60,
    stride: float = 30,
    seq_len: int = 4,
    seq_step: int = 1,
) -> List[dict]:
    """
    与 run_binary.build_binary_dataset 一致，但固定按「未知混合流量」处理：
    文件级 fallback=恶意侧以启用宽松构图 + 弱监督窗口标签 infer_window_label。
    """
    from run_binary import is_informative_graph

    pcap_files = glob.glob(os.path.join(base_dir, "**/*.pcap"), recursive=True)
    if include_pcapng:
        pcap_files += glob.glob(os.path.join(base_dir, "**/*.pcapng"), recursive=True)
    pcap_files = sorted(set(pcap_files))

    dataset: List[dict] = []
    fallback_bin, fallback_tool = 1, "unknown"

    print(f"[-] [inference] 无路径真值，按混合流量构图: {len(pcap_files)} 个 PCAP under {base_dir}")

    for pcap_file in pcap_files:
        if os.path.basename(pcap_file).startswith("."):
            continue
        raw_txs = builder.parse_pcap(pcap_file, count=parse_limit)
        if not raw_txs and parse_limit > 0:
            raw_txs = builder.parse_pcap(pcap_file, count=0)
        if not raw_txs:
            continue

        by_host: Dict[str, List[dict]] = {}
        for tx in raw_txs:
            host = tx.get("src_ip", "")
            if not host:
                continue
            by_host.setdefault(str(host), []).append(tx)

        file_id = os.path.relpath(pcap_file, base_dir)
        file_sample_count = 0

        for host, host_txs in by_host.items():
            host_txs = sorted(host_txs, key=lambda t: t["timestamp"])
            graphs = builder.process_pcap_data(
                host_txs,
                label=fallback_bin,
                visualize=False,
                time_window=time_window,
                stride=stride,
                min_transactions=3,
                min_nodes=2,
                min_real_edges=1,
                max_nodes=200,
                max_edges=4000,
                normalize_edge_attr=True,
            )
            if not graphs:
                graphs = builder.process_pcap_data(
                    host_txs,
                    label=fallback_bin,
                    visualize=False,
                    time_window=time_window,
                    stride=stride,
                    min_transactions=1,
                    min_nodes=1,
                    min_real_edges=0,
                    max_nodes=200,
                    max_edges=4000,
                    normalize_edge_attr=True,
                )
            if not graphs and host_txs:
                one_graph = builder._build_single_graph(
                    host_txs,
                    fallback_bin,
                    False,
                    0,
                    min_nodes=1,
                    min_real_edges=0,
                    max_nodes=200,
                    max_edges=4000,
                    normalize_edge_attr=True,
                )
                graphs = [one_graph] if one_graph is not None else []
            if not graphs:
                continue

            t0 = float(host_txs[0]["timestamp"])
            seq_min_len, node_req, edge_req = 1, 1, 0

            for i in range(0, len(graphs), seq_step):
                seq = graphs[i : i + seq_len]
                seq = [g for g in seq if is_informative_graph(g, min_nodes=node_req, min_real_edges=edge_req)]
                if len(seq) < seq_min_len:
                    continue

                win_start = t0 + i * stride
                win_end = win_start + time_window
                win_txs = [t for t in host_txs if win_start <= float(t["timestamp"]) < win_end]
                bin_label, _, conf = infer_window_label(win_txs, fallback_bin, fallback_tool)

                dataset.append(
                    {
                        "graphs": seq,
                        "bin": bin_label,
                        "weak_window_bin": bin_label,
                        "weak_window_conf": conf,
                        "host": host,
                        "file_id": file_id,
                        "graph_start_index": i,
                        "n_graphs": len(seq),
                    }
                )
                file_sample_count += 1

        print(f"    [File Build] {file_id} | hosts={len(by_host)} | samples={file_sample_count}")

    return dataset


def run_multiclass(
    model_pt: str,
    test_dir: str,
    out_csv: str,
    parse_limit: int,
    include_pcapng: bool,
    max_hex_bytes: int,
    task: str,
    export_filter: str,
) -> int:
    ckpt = torch.load(model_pt, map_location="cpu", weights_only=False)
    bundle = ckpt["bundle"]
    classes: List[str] = list(ckpt["classes"])
    feat_cols: List[str] = list(ckpt["feature_cols"])
    id_to_name = {i: n for i, n in enumerate(classes)}

    patterns = ["**/*.pcap"]
    if include_pcapng:
        patterns.append("**/*.pcapng")
    files: List[str] = []
    for pat in patterns:
        files.extend(glob.glob(os.path.join(test_dir, pat), recursive=True))
    files = sorted(set(files))

    rows_out: List[Dict[str, Any]] = []
    row_seq = 0
    class_to_id = {n: i for i, n in enumerate(classes)}
    y_true_idx: List[int] = []
    y_pred_idx: List[int] = []
    skipped_label = 0
    pred_names_infer: List[str] = []
    pred_names_all: List[str] = []
    file_pred_names: Dict[str, List[str]] = {}
    file_window_counts: Dict[str, int] = {}

    print("\n" + "=" * 62)
    print(" 多分类检测过程")
    print("=" * 62)
    print(f"  任务类型 task = {task}")
    print(f"  测试目录 = {test_dir}")
    print(f"  模型文件 = {model_pt}")
    print(f"  类别表 classes = {classes}")
    print(f"  PCAP 文件数 = {len(files)}")
    print(f"  窗口参数：window={WINDOW_SECS}s, stride={STRIDE_SECS}s, min_tx={MIN_TX_WIN}")
    print(f"  CSV 导出策略 = {export_filter if task == 'inference' else '仅错误样本'}")
    print("=" * 62 + "\n")

    for f_idx, fpath in enumerate(files, start=1):
        if os.path.basename(fpath).startswith("."):
            continue
        rel = os.path.relpath(fpath, test_dir)
        print(f"[MC][{f_idx}/{len(files)}] 解析 PCAP: {rel}")

        true_name: str | None = None
        if task == "mismatch":
            true_bin, true_tool = infer_labels_from_path(fpath)
            true_name = "benign" if true_bin == 0 else true_tool

        txs = parse_pcap(fpath, count=parse_limit)
        if not txs:
            print("    [跳过] 未解析到 HTTP 事务，可能不是明文 HTTP 或 parse_limit 内无 HTTP 请求。")
            continue

        print(f"    HTTP 事务数 = {len(txs)}")
        windows = _transactions_to_windows(
            txs, window_secs=WINDOW_SECS, stride_secs=STRIDE_SECS, min_tx=MIN_TX_WIN
        )
        file_window_counts[rel] = len(windows)
        file_pred_names.setdefault(rel, [])
        if not windows:
            print(f"    [跳过] 未形成多分类窗口：每个窗口至少需要 {MIN_TX_WIN} 条 HTTP 事务。")
            continue
        print(f"    多分类窗口数 = {len(windows)}")
        for w_i, win_txs in enumerate(windows):
            feat = extract_features_from_transactions(win_txs)
            if feat_cols:
                x = np.array([[float(feat[int(c[1:])]) for c in feat_cols]], dtype=np.float32)
            else:
                x = feat.astype(np.float32).reshape(1, -1)

            y_hat = int(predict_ensemble(bundle, x)[0])
            proba = predict_proba_ensemble(bundle, x)[0]
            pred_name = id_to_name.get(y_hat, str(y_hat))
            conf = float(np.max(proba))
            t0w = float(win_txs[0].get("timestamp", 0.0))
            t1w = float(win_txs[-1].get("timestamp", 0.0))
            pred_names_all.append(pred_name)
            file_pred_names.setdefault(rel, []).append(pred_name)

            truth_part = f", true={true_name}" if task == "mismatch" else ""
            print(
                f"    [窗口 {w_i + 1}/{len(windows)}] tx={len(win_txs)} "
                f"t0={t0w:.3f} t1={t1w:.3f}{truth_part} "
                f"=> pred={pred_name} conf={conf:.4f}"
            )

            if task == "mismatch":
                assert true_name is not None
                tid = class_to_id.get(true_name)
                if tid is None:
                    skipped_label += 1
                    continue
                y_true_idx.append(tid)
                y_pred_idx.append(y_hat)

                if pred_name == true_name:
                    continue
                if true_name == "benign" and pred_name != "benign":
                    err_type = "FP"
                    csv_record_type = "false_positive"
                    eval_result = "FALSE_POSITIVE"
                    csv_reason = "真值为良性 benign，但模型判为非 benign；按误报写入 CSV"
                elif true_name != "benign" and pred_name == "benign":
                    err_type = "FN"
                    csv_record_type = "false_negative"
                    eval_result = "FALSE_NEGATIVE"
                    csv_reason = "真值为恶意/非 benign，但模型判为 benign；按漏报写入 CSV"
                else:
                    err_type = "WRONG_FAMILY"
                    csv_record_type = "wrong_family"
                    eval_result = "WRONG_FAMILY"
                    csv_reason = "真值和预测都为恶意/非 benign，但具体家族/类别预测错误；按错分写入 CSV"
            else:
                err_type = ""
                pred_names_infer.append(pred_name)
                if export_filter == "nontrivial" and pred_name == "benign":
                    continue
                csv_record_type = "alert" if pred_name != "benign" else "predicted_benign"
                eval_result = "UNKNOWN_NO_GROUND_TRUTH"
                csv_reason = "inference 模式没有路径真值；这里只表示模型预测结果，不代表误报/漏报"

            t0w = float(win_txs[0].get("timestamp", 0.0))
            t1w = float(win_txs[-1].get("timestamp", 0.0))

            for ti, tx in enumerate(win_txs):
                row_seq += 1
                raw = tx.get("raw_request", tx.get("raw", b"")) or b""
                row: Dict[str, Any] = {
                    "row_id": f"mc_{row_seq:07d}",
                    "csv_record_type": csv_record_type,
                    "eval_result": eval_result,
                    "csv_reason": csv_reason,
                    "task": task,
                    "mode": "multiclass",
                    "has_ground_truth": 1 if task == "mismatch" else 0,
                    "true_label": true_name if task == "mismatch" else "UNKNOWN",
                    "pred_label": pred_name,
                    "pred_binary_text": "恶意/非benign" if pred_name != "benign" else "良性/benign",
                    "pcap_rel": rel,
                    "pred_confidence": f"{conf:.6f}",
                    "window_index": w_i,
                    "window_t0": f"{t0w:.6f}",
                    "window_t1": f"{t1w:.6f}",
                    "tx_index_in_window": ti,
                    "src_ip": tx.get("src_ip", ""),
                    "dst_ip": tx.get("dst_ip", ""),
                    "src_port": tx.get("src_port", ""),
                    "dst_port": tx.get("dst_port", ""),
                    "proto": "TCP",
                    "method": tx.get("method", ""),
                    "url_path": tx.get("url_path", tx.get("url", "")),
                    "host": tx.get("host", (tx.get("headers") or {}).get("Host", "")),
                    "headers_json": _headers_str(tx.get("headers") or {}),
                    "payload_len": len(raw),
                    "request_raw_hex_preview": _hex_preview(raw, max_hex_bytes),
                }
                if task == "mismatch":
                    row["error_type"] = err_type
                rows_out.append(row)

    print("\n" + "=" * 62)
    print(" 多分类最终预测标签汇总")
    print("=" * 62)
    if pred_names_all:
        total_counter = collections.Counter(pred_names_all)
        print(f"  总窗口数 = {len(pred_names_all)}")
        print("  全局标签分布：")
        for name, cnt in total_counter.most_common():
            print(f"    {name:20s}  {cnt:6d}")
        print("\n  按 PCAP 的最终标签：")
        for rel, names in file_pred_names.items():
            if not names:
                print(f"    {rel}: 无有效窗口")
                continue
            c = collections.Counter(names)
            final_label, final_cnt = c.most_common(1)[0]
            avg_conf_note = "窗口多数投票"
            print(
                f"    {rel}: final_label={final_label} "
                f"({final_cnt}/{len(names)} 窗口, {avg_conf_note}); distribution={dict(c)}"
            )
    else:
        print("  未得到任何多分类预测标签。请检查 PCAP 是否包含明文 HTTP、parse_limit 是否过小、窗口内事务数是否不足。")
    print("=" * 62 + "\n")

    if task == "mismatch":
        _print_multiclass_mismatch_metrics(y_true_idx, y_pred_idx, classes, skipped_label)
    else:
        _print_multiclass_inference_summary(pred_names_infer)

    _ensure_dir(out_csv)
    if not rows_out:
        if task == "mismatch" and os.path.exists(out_csv):
            os.remove(out_csv)
            print(f"[INFO] 多分类：本次无误报/漏报/错分，已删除旧 CSV -> {out_csv}")
        else:
            print("[INFO] 多分类：CSV 无数据行（inference 过滤后无窗口，或 mismatch 无误报/漏报/错分）。")
        return 0

    fieldnames = list(rows_out[0].keys())
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows_out)
    print(f"[INFO] 多分类：已写入 {len(rows_out)} 行 -> {out_csv}")
    return len(rows_out)


def run_binary(
    model_pt: str,
    test_dir: str,
    out_csv: str,
    parse_limit: int,
    include_pcapng: bool,
    max_hex_bytes: int,
    device_arg: str,
    task: str,
    export_filter: str,
) -> int:
    from graph_builder import GraphBuilder
    from run_binary import (
        SAGE_GAT_BinaryModel,
        build_binary_dataset,
        decide_malicious_dual_gate,
        move_graphs,
        resolve_device,
    )

    ckpt = torch.load(model_pt, map_location="cpu", weights_only=False)
    state = ckpt["model_state_dict"]
    threshold = float(ckpt.get("threshold", 0.5))
    score_mode = ckpt.get("score_mode", "hybrid")
    saved_args = ckpt.get("args") or {}

    dual_margin_low = float(saved_args.get("dual_margin_low", 0.05))
    dual_margin_high = float(saved_args.get("dual_margin_high", 0.02))
    consistency_ratio = float(saved_args.get("consistency_ratio", 0.4))
    consistency_run = int(saved_args.get("consistency_run", 2))

    time_window = 60
    stride = 30
    seq_len = 4
    seq_step = 1

    device = resolve_device(device_arg)
    model = SAGE_GAT_BinaryModel().to(device)
    model.load_state_dict(state)
    model.eval()

    builder = GraphBuilder()
    if task == "inference":
        ds = build_unlabeled_binary_dataset(
            builder,
            test_dir,
            parse_limit=parse_limit,
            include_pcapng=include_pcapng,
            time_window=time_window,
            stride=stride,
            seq_len=seq_len,
            seq_step=seq_step,
        )
    else:
        ds = build_binary_dataset(
            builder,
            test_dir,
            parse_limit=parse_limit,
            max_files=0,
            seq_len=seq_len,
            seq_step=seq_step,
            time_window=time_window,
            stride=stride,
            use_weak_labels=False,
            include_pcapng=include_pcapng,
            enable_full_retry=True,
            purify_malware=False,
        )

    rows_out: List[Dict[str, Any]] = []
    row_seq = 0
    y_true_all: List[int] = []
    y_pred_all: List[int] = []
    pred_infer: List[int] = []

    cache: Dict[Tuple[str, str], Tuple[List[dict], float]] = {}

    def _load_host_txs(pcap_abs: str, host: str) -> Tuple[List[dict], float]:
        key = (pcap_abs, host)
        if key in cache:
            return cache[key]
        txs = builder.parse_pcap(pcap_abs, count=parse_limit)
        if not txs and parse_limit > 0:
            txs = builder.parse_pcap(pcap_abs, count=0)
        by_host: Dict[str, List[dict]] = {}
        for tx in txs:
            h = tx.get("src_ip", "")
            if not h:
                continue
            by_host.setdefault(str(h), []).append(tx)
        lst = sorted(by_host.get(host, []), key=lambda t: float(t["timestamp"]))
        t0 = float(lst[0]["timestamp"]) if lst else 0.0
        cache[key] = (lst, t0)
        return cache[key]

    for s in ds:
        graphs = move_graphs(s["graphs"], device)
        with torch.no_grad():
            out = model(graphs)
            pred, mal_p = decide_malicious_dual_gate(
                out,
                s["graphs"],
                threshold,
                score_mode=score_mode,
                dual_margin_low=dual_margin_low,
                dual_margin_high=dual_margin_high,
                consistency_ratio=consistency_ratio,
                consistency_run=consistency_run,
            )
        pred = int(pred)

        if task == "mismatch":
            true_bin = int(s.get("target_bin", s.get("raw_bin", s["bin"])))
            y_true_all.append(true_bin)
            y_pred_all.append(pred)
            if true_bin == pred:
                err_type = "TN" if true_bin == 0 else "TP"
                csv_record_type = "true_negative" if true_bin == 0 else "true_positive"
                eval_result = "TRUE_NEGATIVE" if true_bin == 0 else "TRUE_POSITIVE"
                csv_reason = "路径真值与模型预测一致；按源主机样本写入 CSV，便于查看二分类判断结果"
            elif true_bin == 0 and pred == 1:
                err_type = "FP"
                csv_record_type = "false_positive"
                eval_result = "FALSE_POSITIVE"
                csv_reason = "真值为良性 benign，但模型判为恶意 malicious；按误报写入 CSV"
            else:
                err_type = "FN"
                csv_record_type = "false_negative"
                eval_result = "FALSE_NEGATIVE"
                csv_reason = "真值为恶意 malicious，但模型判为良性 benign；按漏报写入 CSV"
        else:
            true_bin = None
            pred_infer.append(pred)
            if export_filter == "alerts_only" and pred == 0:
                continue
            csv_record_type = "alert" if pred == 1 else "predicted_benign"
            eval_result = "UNKNOWN_NO_GROUND_TRUTH"
            csv_reason = "inference 模式没有路径真值；这里只表示模型预测结果，不代表误报/漏报"

        file_id = s.get("file_id", "")
        host = str(s.get("host", ""))
        pcap_abs = os.path.normpath(os.path.join(test_dir, file_id))
        host_txs, t0 = _load_host_txs(pcap_abs, host)
        if not host_txs:
            continue

        if task == "inference":
            gi = int(s.get("graph_start_index", 0))
            ng = int(s.get("n_graphs", len(s["graphs"])))
            win_txs = _time_union_txs_binary(host_txs, t0, float(stride), float(time_window), gi, ng)
        else:
            win_txs = host_txs

        t_lo = float(win_txs[0].get("timestamp", 0.0)) if win_txs else 0.0
        t_hi = float(win_txs[-1].get("timestamp", 0.0)) if win_txs else 0.0

        for ti, tx in enumerate(win_txs):
            row_seq += 1
            raw = tx.get("raw", b"") or b""
            row: Dict[str, Any] = {
                "row_id": f"bin_{row_seq:07d}",
                "csv_record_type": csv_record_type,
                "eval_result": eval_result,
                "csv_reason": csv_reason,
                "task": task,
                "mode": "binary",
                "has_ground_truth": 1 if task == "mismatch" else 0,
                "true_binary": true_bin if task == "mismatch" else "UNKNOWN",
                "true_binary_text": ("恶意/malicious" if true_bin == 1 else "良性/benign") if task == "mismatch" else "UNKNOWN",
                "pred_binary": pred,
                "pred_binary_text": "恶意/malicious" if pred == 1 else "良性/benign",
                "pcap_rel": file_id,
                "malicious_score": f"{float(mal_p):.6f}",
                "threshold": f"{threshold:.6f}",
                "score_mode": score_mode,
                "host": host,
                "tx_scope": "window_union" if task == "inference" else "full_host_in_pcap",
                "window_t0": f"{t_lo:.6f}",
                "window_t1": f"{t_hi:.6f}",
                "tx_index": ti,
                "src_ip": tx.get("src_ip", ""),
                "dst_ip": tx.get("dst_ip", ""),
                "src_port": tx.get("src_port", ""),
                "dst_port": tx.get("dst_port", ""),
                "proto": "TCP",
                "method": tx.get("method", ""),
                "url_path": tx.get("url_path", ""),
                "host_header": (tx.get("headers") or {}).get("Host", ""),
                "headers_json": _headers_str(tx.get("headers") or {}),
                "payload_len": len(raw),
                "request_raw_hex_preview": _hex_preview(raw, max_hex_bytes),
            }
            if task == "inference":
                row["weak_window_bin"] = s.get("weak_window_bin", "")
                row["weak_window_conf"] = f"{float(s.get('weak_window_conf', 0.0)):.4f}"
                row["note"] = "weak_window_* 为启发式弱标签，非真值；pred_binary 为模型输出"
            else:
                row["error_type"] = err_type
            rows_out.append(row)

    if task == "mismatch":
        _print_binary_mismatch_metrics(y_true_all, y_pred_all)
    else:
        _print_binary_inference_summary(pred_infer)

    _ensure_dir(out_csv)
    if not rows_out:
        if task == "mismatch" and os.path.exists(out_csv):
            os.remove(out_csv)
            print(f"[INFO] 二分类：无可写入源主机样本，已删除旧 CSV -> {out_csv}")
        else:
            print("[INFO] 二分类：CSV 无数据行（可能没有可解析的 HTTP 源主机窗口，或 inference 的 alerts_only 过滤后无恶意窗口）。")
        return 0

    fieldnames = list(rows_out[0].keys())
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows_out)
    print(f"[INFO] 二分类：已写入 {len(rows_out)} 行 -> {out_csv}")
    return len(rows_out)


def main() -> None:
    ap = argparse.ArgumentParser(description="test_pcap：无标签推理 / 有标签误报漏报 CSV")
    ap.add_argument(
        "--task",
        choices=("inference", "mismatch"),
        default="inference",
        help="inference=混合未知 pcap；mismatch=路径真值下终端打印完整指标，CSV 仅写预测错误（FP/FN）",
    )
    ap.add_argument("--mode", choices=("binary", "multiclass"), required=True)
    ap.add_argument("--model_pt", required=True)
    ap.add_argument("--test_dir", default="raw_pcap/test_pcap")
    ap.add_argument("--out_csv", default="results/test_pcap_output.csv")
    ap.add_argument("--parse_limit", type=int, default=200000)
    ap.add_argument("--include_pcapng", action="store_true")
    ap.add_argument("--max_hex_bytes", type=int, default=512)
    ap.add_argument("--device", default="auto")
    ap.add_argument(
        "--export_filter",
        default="alerts_only",
        choices=("all", "alerts_only", "suspicious", "nontrivial"),
        help="仅 inference：all=全部窗口/样本；alerts_only=二分类仅 pred=1、多分类排除预测 benign。"
        "suspicious/nontrivial 为兼容旧名，分别等同 alerts_only。",
    )
    args = ap.parse_args()

    test_dir = os.path.abspath(args.test_dir)
    if not os.path.isdir(test_dir):
        print(f"[ERROR] 测试目录不存在: {test_dir}", file=sys.stderr)
        sys.exit(2)

    parse_limit = 0 if args.parse_limit <= 0 else int(args.parse_limit)

    ef = args.export_filter
    if ef == "suspicious":
        ef = "alerts_only"
    if ef == "nontrivial":
        ef = "alerts_only"
    bin_filter = "all" if ef == "all" else "suspicious"
    mc_filter = "all" if ef == "all" else "nontrivial"

    if args.mode == "multiclass":
        run_multiclass(
            args.model_pt,
            test_dir,
            args.out_csv,
            parse_limit,
            args.include_pcapng,
            args.max_hex_bytes,
            args.task,
            mc_filter if args.task == "inference" else "all",
        )
    else:
        run_binary(
            args.model_pt,
            test_dir,
            args.out_csv,
            parse_limit,
            args.include_pcapng,
            args.max_hex_bytes,
            args.device,
            args.task,
            bin_filter if args.task == "inference" else "all",
        )


if __name__ == "__main__":
    main()
