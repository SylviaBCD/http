#!/usr/bin/env python3
"""
HTTP 隐蔽隧道检测前端的后端：上传 PCAP → 调用 eval_test_pcap_mismatches.py → 返回终端输出与 CSV 下载。

在项目根目录运行:
  source venv/bin/activate
  pip install flask
  python front/server.py

浏览器打开: http://127.0.0.1:8765
"""

from __future__ import annotations

import collections
import csv
import os
import re
import shutil
import subprocess
import sys
import uuid
from pathlib import Path

from flask import Flask, jsonify, request, send_file, send_from_directory
from werkzeug.utils import secure_filename

ROOT = Path(__file__).resolve().parent.parent
FRONT = Path(__file__).resolve().parent
UPLOAD_ROOT = ROOT / "upload_jobs"
DATASET_ROOT = ROOT / "front_datasets"
# 优先使用 venv 的 python3（与 pip 安装目标一致）
_VENV = ROOT / "venv" / "bin"
VENV_PY = _VENV / "python3" if (_VENV / "python3").is_file() else _VENV / "python"
EVAL_SCRIPT = ROOT / "eval_test_pcap_mismatches.py"

ALLOWED_EXT = {".pcap", ".pcapng"}
ALLOWED_DATASET_EXT = {".pcap", ".pcapng", ".csv"}
LATEST_RESULT_JOB_ID: str | None = None
HISTORY_FILE = UPLOAD_ROOT / "detection_history.jsonl"
MAX_HISTORY_ENTRIES = 200

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 4 * 1024 * 1024 * 1024  # 4GB 单次请求上限，支持一次上传较大的 PCAP 文件夹


@app.errorhandler(413)
def request_entity_too_large(_err):
    return jsonify({"ok": False, "error": "上传内容过大：请减少 PCAP 数量/大小，或分批上传文件夹。"}), 413


def _safe_job_dir(job_id: str) -> Path | None:
    if not job_id or ".." in job_id or "/" in job_id or "\\" in job_id:
        return None
    p = (UPLOAD_ROOT / job_id).resolve()
    try:
        p.relative_to(UPLOAD_ROOT.resolve())
    except ValueError:
        return None
    return p


def _safe_upload_relpath(filename: str) -> Path | None:
    """保留浏览器文件夹上传的相对路径，同时防止路径穿越。"""
    if not filename:
        return None
    raw_parts = Path(filename.replace("\\", "/")).parts
    safe_parts: list[str] = []
    for part in raw_parts:
        if part in ("", ".", ".."):
            continue
        safe = secure_filename(part)
        if safe:
            safe_parts.append(safe)
    if not safe_parts:
        return None
    rel = Path(*safe_parts)
    if rel.is_absolute() or ".." in rel.parts:
        return None
    return rel


def _save_uploads(files, dest: Path) -> int:
    dest.mkdir(parents=True, exist_ok=True)
    n = 0
    for f in files:
        if not f or not f.filename:
            continue
        rel = _safe_upload_relpath(f.filename)
        if rel is None:
            continue
        ext = rel.suffix.lower()
        if ext not in ALLOWED_EXT:
            continue
        parent = dest / rel.parent
        parent.mkdir(parents=True, exist_ok=True)
        base = rel.stem
        out = parent / rel.name
        i = 1
        while out.exists():
            out = parent / f"{base}_{i}{ext}"
            i += 1
        f.save(out)
        n += 1
    return n


def _safe_dataset_path(filename: str) -> Path | None:
    if not filename or "/" in filename or "\\" in filename or ".." in filename:
        return None
    p = (DATASET_ROOT / filename).resolve()
    try:
        p.relative_to(DATASET_ROOT.resolve())
    except ValueError:
        return None
    return p


def _human_size(n: int) -> str:
    units = ["B", "KB", "MB", "GB"]
    v = float(n)
    for u in units:
        if v < 1024 or u == units[-1]:
            return f"{v:.1f} {u}" if u != "B" else f"{int(v)} B"
        v /= 1024
    return f"{n} B"


def _append_detection_history(entry: dict) -> None:
    UPLOAD_ROOT.mkdir(parents=True, exist_ok=True)
    import json

    with HISTORY_FILE.open("a", encoding="utf-8") as f:
        f.write(json.dumps(entry, ensure_ascii=False) + "\n")


def _read_detection_history(limit: int = 100) -> list[dict]:
    if not HISTORY_FILE.is_file():
        return []
    items: list[dict] = []
    import json

    try:
        with HISTORY_FILE.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    items.append(json.loads(line))
                except ValueError:
                    continue
    except OSError:
        return []
    return items[-limit:]


def _dataset_rows() -> list[dict]:
    DATASET_ROOT.mkdir(parents=True, exist_ok=True)
    rows = []
    for p in sorted(DATASET_ROOT.iterdir(), key=lambda x: x.stat().st_mtime, reverse=True):
        if not p.is_file() or p.name.startswith("."):
            continue
        ext = p.suffix.lower()
        if ext not in ALLOWED_DATASET_EXT:
            continue
        st = p.stat()
        rows.append(
            {
                "filename": p.name,
                "type": ext.lstrip(".").upper(),
                "mtime": st.st_mtime,
                "size": st.st_size,
                "size_human": _human_size(st.st_size),
                "download_path": f"/api/datasets/download/{p.name}",
            }
        )
    return rows


@app.route("/")
def index_page():
    return send_from_directory(FRONT, "index.html")


@app.route("/favicon.ico")
def favicon():
    return ("", 204)


@app.route("/api/datasets", methods=["GET"])
def list_datasets():
    return jsonify({"ok": True, "datasets": _dataset_rows()})


@app.route("/api/datasets/upload", methods=["POST"])
def upload_dataset():
    DATASET_ROOT.mkdir(parents=True, exist_ok=True)
    files = request.files.getlist("dataset_files")
    if not files:
        return jsonify({"ok": False, "error": "请选择至少一个 PCAP/PCAPNG/CSV 文件。"}), 400

    saved = []
    skipped = []
    for f in files:
        if not f or not f.filename:
            continue
        name = secure_filename(f.filename)
        ext = Path(name).suffix.lower()
        if ext not in ALLOWED_DATASET_EXT:
            skipped.append(f.filename)
            continue
        base = Path(name).stem
        out = DATASET_ROOT / name
        i = 1
        while out.exists():
            out = DATASET_ROOT / f"{base}_{i}{ext}"
            i += 1
        f.save(out)
        saved.append(out.name)

    if not saved:
        return jsonify({"ok": False, "error": "未保存任何文件，仅支持 .pcap/.pcapng/.csv。", "skipped": skipped}), 400
    return jsonify({"ok": True, "saved": saved, "skipped": skipped, "datasets": _dataset_rows()})


@app.route("/api/datasets/download/<path:filename>", methods=["GET"])
def download_dataset(filename: str):
    path = _safe_dataset_path(filename)
    if not path or not path.is_file():
        return jsonify({"error": "文件不存在"}), 404
    return send_file(path, as_attachment=True, download_name=path.name)


@app.route("/api/health", methods=["GET"])
def health():
    sk_ver = ""
    sk_path = ""
    try:
        import sklearn

        sk_ver = sklearn.__version__
        sk_path = sklearn.__file__
    except ImportError:
        sk_ver = "missing"
    return jsonify(
        {
            "ok": True,
            "project_root": str(ROOT),
            "venv_python": str(VENV_PY),
            "eval_script": str(EVAL_SCRIPT),
            "sklearn_version": sk_ver,
            "sklearn_path": sk_path,
        }
    )


@app.route("/api/http-detect", methods=["POST"])
def http_detect():
    global LATEST_RESULT_JOB_ID
    if not VENV_PY.is_file():
        return jsonify({"ok": False, "error": f"未找到 venv Python: {VENV_PY}"}), 500
    if not EVAL_SCRIPT.is_file():
        return jsonify({"ok": False, "error": f"未找到脚本: {EVAL_SCRIPT}"}), 500

    mode = request.form.get("mode", "binary").strip().lower()
    if mode not in ("binary", "multiclass"):
        return jsonify({"ok": False, "error": "mode 必须是 binary 或 multiclass"}), 400

    multiclass_variant = request.form.get("multiclass_variant", "tools").strip().lower()
    if multiclass_variant not in ("tools", "legacy"):
        return jsonify({"ok": False, "error": "multiclass_variant 必须是 tools 或 legacy"}), 400

    task = request.form.get("task", "inference").strip().lower()
    if task not in ("inference", "mismatch"):
        return jsonify({"ok": False, "error": "task 必须是 inference 或 mismatch"}), 400

    parse_limit_raw = request.form.get("parse_limit", "50000").strip()
    try:
        parse_limit = int(parse_limit_raw)
    except ValueError:
        return jsonify({"ok": False, "error": "parse_limit 必须是整数"}), 400
    if parse_limit < 0:
        return jsonify({"ok": False, "error": "parse_limit 不能小于 0"}), 400

    export_filter = request.form.get("export_filter", "alerts_only").strip().lower()
    if export_filter not in ("alerts_only", "all"):
        return jsonify({"ok": False, "error": "export_filter 必须是 alerts_only 或 all"}), 400

    benign_files = request.files.getlist("benign_files")
    malware_files = request.files.getlist("malware_files")
    mixed_files = request.files.getlist("mixed_files")

    job_id = str(uuid.uuid4())
    work = UPLOAD_ROOT / job_id
    labeled = work / "labeled"
    mixed_dir = work / "mixed"
    labeled_benign = labeled / "benign"
    labeled_malware = labeled / "malware"

    try:
        nb = _save_uploads(benign_files, labeled_benign)
        nm = _save_uploads(malware_files, labeled_malware)
        nx = _save_uploads(mixed_files, mixed_dir)
    except OSError as e:
        shutil.rmtree(work, ignore_errors=True)
        if getattr(e, "errno", None) == 28:
            return jsonify(
                {
                    "ok": False,
                    "error": "磁盘空间不足，无法保存上传的 PCAP。请先清理 upload_jobs/、front_datasets/ 或系统磁盘空间后再重试。",
                }
            ), 507
        return jsonify({"ok": False, "error": f"保存上传文件失败: {e}"}), 500

    if task == "mismatch":
        if nb + nm == 0:
            shutil.rmtree(work, ignore_errors=True)
            return jsonify(
                {"ok": False, "error": "带标签检测至少需在「正常」或「恶意」区上传一个 PCAP。"}
            ), 400
        test_dir = labeled
        out_csv = work / "http_detect_result.csv"
        cmd_task = "mismatch"
    else:
        if nx == 0:
            shutil.rmtree(work, ignore_errors=True)
            return jsonify({"ok": False, "error": "混合推理需在「混合/未知」区上传至少一个 PCAP。"}), 400
        test_dir = mixed_dir
        out_csv = work / "http_detect_result.csv"
        cmd_task = "inference"

    model_pt = _resolve_model_path(mode, multiclass_variant)
    if not model_pt.is_file():
        shutil.rmtree(work, ignore_errors=True)
        return jsonify({"ok": False, "error": f"未找到模型文件: {model_pt}，请先训练并保存模型。"}), 400

    cmd = [
        str(VENV_PY),
        str(EVAL_SCRIPT),
        "--task",
        cmd_task,
        "--mode",
        mode,
        "--model_pt",
        str(model_pt),
        "--test_dir",
        str(test_dir),
        "--out_csv",
        str(out_csv),
        "--include_pcapng",
        "--parse_limit",
        str(parse_limit),
        "--export_filter",
        export_filter,
    ]

    env = os.environ.copy()
    env.setdefault("MPLCONFIGDIR", str(ROOT / ".mplconfig"))

    try:
        proc = subprocess.run(
            cmd,
            cwd=str(ROOT),
            capture_output=True,
            text=True,
            timeout=3600,
            env=env,
        )
    except subprocess.TimeoutExpired:
        shutil.rmtree(work, ignore_errors=True)
        return jsonify({"ok": False, "error": "检测超时（>1h）。"}), 500
    except Exception as e:
        shutil.rmtree(work, ignore_errors=True)
        return jsonify({"ok": False, "error": str(e)}), 500

    stdout = (proc.stdout or "") + ("\n" + proc.stderr if proc.stderr else "")
    csv_ok = out_csv.is_file() and out_csv.stat().st_size > 0
    if csv_ok:
        LATEST_RESULT_JOB_ID = job_id

    multiclass_final: list[dict] = []
    if mode == "multiclass":
        multiclass_final = _parse_multiclass_final_from_stdout(proc.stdout or "")
        if not multiclass_final and csv_ok:
            multiclass_final = _extract_multiclass_final_labels(out_csv)
        if multiclass_final:
            stdout = _format_multiclass_final_text(multiclass_final) + (stdout or "")
            try:
                import json

                final_json = work / "multiclass_final.json"
                final_json.write_text(
                    json.dumps(multiclass_final, ensure_ascii=False, indent=2),
                    encoding="utf-8",
                )
            except OSError:
                pass

    result_text = ""
    if mode == "multiclass" and multiclass_final:
        labels = [str(item.get('final_label', 'UNKNOWN')) for item in multiclass_final[:3] if item.get('final_label')]
        result_text = "；".join(labels)
    elif mode == "binary":
        result_text = "二分类检测已完成"

    history_entry = {
        "job_id": job_id,
        "time": __import__("datetime").datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "mode": mode,
        "task": cmd_task,
        "status": "正常" if proc.returncode == 0 else "异常",
        "result_tag": result_text or ("正常流量" if proc.returncode == 0 else "异常流量"),
        "result_text": result_text or (multiclass_final[0].get('final_label', '') if multiclass_final else ""),
        "detected_result": result_text or (multiclass_final[0].get('final_label', '') if multiclass_final else ""),
        "file": " / ".join(filter(None, [f"正常{nb}个" if nb else "", f"恶意{nm}个" if nm else "", f"混合{nx}个" if nx else ""])) or "未选择文件",
        "count": nb + nm + nx,
        "summary": f"{result_text + '，' if result_text else ''}解析包数={parse_limit if parse_limit else '全量'}，CSV={'生成' if csv_ok else '未生成'}",
        "download_path": f"/api/download/{job_id}/http_detect_result.csv" if csv_ok else None,
        "csv_ready": csv_ok,
        "stdout": stdout,
    }
    _append_detection_history(history_entry)

    return jsonify(
        {
            "ok": proc.returncode == 0,
            "returncode": proc.returncode,
            "stdout": stdout or "(无标准输出)",
            "csv_ready": csv_ok,
            "download_path": f"/api/download/{job_id}/http_detect_result.csv" if csv_ok else None,
            "job_id": job_id,
            "mode": mode,
            "task": cmd_task,
            "model_pt": str(model_pt.relative_to(ROOT)) if model_pt.is_relative_to(ROOT) else str(model_pt),
            "multiclass_final": multiclass_final,
        }
    )


@app.route("/api/latest-result", methods=["GET"])
def latest_result():
    if not LATEST_RESULT_JOB_ID:
        return jsonify({"ok": False, "error": "暂无检测结果，请先在 HTTP 隧道检测页面运行一次检测。"}), 404
    job_dir = _safe_job_dir(LATEST_RESULT_JOB_ID)
    if not job_dir:
        return jsonify({"ok": False, "error": "最近任务路径无效。"}), 404
    csv_path = job_dir / "http_detect_result.csv"
    if not csv_path.is_file() or csv_path.stat().st_size <= 0:
        return jsonify({"ok": False, "error": "最近任务没有可下载的 CSV。"}), 404
    return jsonify(
        {
            "ok": True,
            "job_id": LATEST_RESULT_JOB_ID,
            "download_path": f"/api/download/{LATEST_RESULT_JOB_ID}/http_detect_result.csv",
            "size_bytes": csv_path.stat().st_size,
        }
    )


def _read_result_csv(job_id: str | None = None) -> tuple[str, Path] | tuple[None, None]:
    jid = job_id or LATEST_RESULT_JOB_ID
    if not jid:
        return None, None
    job_dir = _safe_job_dir(jid)
    if not job_dir:
        return None, None
    csv_path = job_dir / "http_detect_result.csv"
    if not csv_path.is_file() or csv_path.stat().st_size <= 0:
        return None, None
    return jid, csv_path


def _resolve_model_path(mode: str, multiclass_variant: str) -> Path:
    """binary -> binary_model.pt; multiclass -> tools（47类）或 legacy GNN 模型。"""
    if mode == "binary":
        return ROOT / "models" / "binary_model.pt"
    variant = (multiclass_variant or "tools").strip().lower()
    if variant == "legacy":
        return ROOT / "models" / "multiclass_model.pt"
    tools_pt = ROOT / "models" / "tools_multiclass_model.pt"
    if tools_pt.is_file():
        return tools_pt
    return ROOT / "models" / "multiclass_model.pt"


def _infer_true_label_from_pcap_rel(rel: str) -> str:
    """从 PCAP 相对路径提取原始标签，优先使用 malware/ 下的家族目录名。"""
    rel_path = Path(str(rel).replace("\\", "/"))
    parts = [p for p in rel_path.parts if p]
    lower_parts = [p.lower() for p in parts]
    label = ""
    if "malware" in lower_parts:
        idx = lower_parts.index("malware")
        if idx + 1 < len(parts):
            label = parts[idx + 1]
    elif "benign" in lower_parts:
        label = "benign"
    if not label:
        stem = Path(rel_path.name).stem.strip()
        if not stem:
            return rel_path.name or "UNKNOWN"
        pieces = [p for p in re.split(r"[_\s]+", stem) if p]
        ignored = {"http", "https", "pcap", "pcapng"}
        kept = [p for p in pieces if p.lower() not in ignored]
        label = kept[0] if kept else stem
    return _normalize_display_label(label)


def _label_key(label: str) -> str:
    value = (label or "").strip().lower()
    value = re.sub(r"\.(pcapng|pcap)$", "", value)
    value = value.replace("-", "_").replace(" ", "_")
    value = re.sub(r"_http(_merged)?$", "", value)
    value = re.sub(r"_merged$", "", value)
    value = re.sub(r"_webshell$", "", value)
    return value.strip("_")


def _normalize_display_label(label: str) -> str:
    value = (label or "").strip()
    key = _label_key(value)
    aliases = {
        "nsis": "Nsis-ay",
        "nsis_ay": "Nsis-ay",
        "bin": "bin",
        "bin_http": "bin",
        "godzillaaesraw": "GodzillaAESRAW",
        "godzillaaesraw_http": "GodzillaAESRAW",
        "burpsuite": "burpsuite",
        "burpsuite_http": "burpsuite",
        "http_tunnel": "tunnel",
        "http_htunnel": "tunnel",
        "httptunnel": "tunnel",
        "htunnel": "tunnel",
        "tunnel": "tunnel",
        "caidao": "caidao",
        "caidao_webshell": "caidao",
        "菜刀": "caidao",
        "fulcrom": "Fulcrom",
        "htbot": "Htbot",
        "tunna": "Tunna",
        "filvarbitter": "filvarBitter",
    }
    return aliases.get(key, value)


def _labels_match(true_label: str, pred_label: str) -> bool:
    return _label_key(_normalize_display_label(true_label)) == _label_key(_normalize_display_label(pred_label))


def _extract_multiclass_final_labels(csv_path: Path) -> list[dict]:
    """按 PCAP 对 pred_label 多数投票，并用文件名作为真实标签。"""
    file_items: dict[str, list[tuple[str, float]]] = collections.defaultdict(list)
    with csv_path.open("r", newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        for row in reader:
            if str(row.get("mode", "")).lower() != "multiclass":
                continue
            rel = str(row.get("pcap_rel", "")).strip()
            label = _normalize_display_label(str(row.get("pred_label", "")).strip())
            if not rel or not label:
                continue
            try:
                conf = float(row.get("pred_confidence", 0) or 0)
            except (TypeError, ValueError):
                conf = 0.0
            file_items[rel].append((label, conf))

    results: list[dict] = []
    for rel in sorted(file_items):
        items = file_items[rel]
        labels = [x[0] for x in items]
        counter = collections.Counter(labels)
        final_label, votes = counter.most_common(1)[0]
        confs = [x[1] for x in items if x[0] == final_label]
        avg_conf = sum(confs) / len(confs) if confs else 0.0
        true_label = _infer_true_label_from_pcap_rel(rel)
        is_correct = _labels_match(true_label, final_label) if true_label != "UNKNOWN" else None
        results.append(
            {
                "pcap": rel,
                "true_label": true_label,
                "final_label": final_label,
                "is_correct": is_correct,
                "votes": votes,
                "total_windows": len(labels),
                "confidence": round(avg_conf, 4),
                "distribution": dict(counter),
            }
        )
    return results


def _parse_multiclass_final_from_stdout(stdout: str) -> list[dict]:
    """从 eval 脚本终端输出解析「按 PCAP 的最终标签」行（CSV 为空时的兜底）。"""
    results: list[dict] = []
    pat = re.compile(
        r"^\s+(.+?):\s+final_label=(\S+)\s+\((\d+)/(\d+)\s+窗口",
        re.MULTILINE,
    )
    for m in pat.finditer(stdout or ""):
        rel = m.group(1).strip()
        true_label = _infer_true_label_from_pcap_rel(rel)
        final_label = _normalize_display_label(m.group(2).strip())
        results.append(
            {
                "pcap": rel,
                "true_label": true_label,
                "final_label": final_label,
                "is_correct": _labels_match(true_label, final_label) if true_label != "UNKNOWN" else None,
                "votes": int(m.group(3)),
                "total_windows": int(m.group(4)),
                "confidence": None,
                "distribution": {},
            }
        )
    return results


def _format_multiclass_final_text(finals: list[dict]) -> str:
    if not finals:
        return ""
    lines = [
        "",
        "=" * 62,
        " 多分类最终识别结果（每个 PCAP 的投票类别）",
        "=" * 62,
    ]
    for item in finals:
        conf_s = (
            f", 置信度={item['confidence']:.4f}"
            if item.get("confidence") is not None
            else ""
        )
        lines.append(
            f"  {item['pcap']}\n"
            f"    => {item['final_label']}  "
            f"({item['votes']}/{item['total_windows']} 窗口{conf_s})"
        )
    lines.append("=" * 62)
    lines.append("")
    return "\n".join(lines)


def _row_is_alarm(row: dict) -> bool:
    record_type = str(row.get("csv_record_type", "")).lower()
    eval_result = str(row.get("eval_result", "")).lower()
    pred_label = str(row.get("pred_label", "")).lower()
    pred_binary = str(row.get("pred_binary", "")).lower()
    pred_text = str(row.get("pred_binary_text", "")).lower()
    return (
        "alert" in record_type
        or "false" in record_type
        or "wrong" in record_type
        or "false" in eval_result
        or "wrong" in eval_result
        or pred_binary == "1"
        or (pred_label not in ("", "benign", "unknown") and bool(pred_label))
        or "恶意" in pred_text
    )


def _read_multiclass_final(job_dir: Path) -> list[dict]:
    final_json = job_dir / "multiclass_final.json"
    if not final_json.is_file():
        return []
    try:
        import json

        data = json.loads(final_json.read_text(encoding="utf-8"))
        return data if isinstance(data, list) else []
    except (OSError, ValueError, TypeError):
        return []


def _csv_rows_and_summary(csv_path: Path, max_rows: int | None = None) -> tuple[list[str], list[dict], dict]:
    rows: list[dict] = []
    total_rows = 0
    alarm_count = 0
    binary_benign_count = 0
    binary_malicious_count = 0
    binary_true_benign_count = 0
    binary_true_malicious_count = 0
    mode = ""
    task = ""
    with csv_path.open("r", newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        columns = list(reader.fieldnames or [])
        for row in reader:
            total_rows += 1
            if not mode:
                mode = str(row.get("mode", ""))
            if not task:
                task = str(row.get("task", ""))
            if _row_is_alarm(row):
                alarm_count += 1

            pred_binary = str(row.get("pred_binary", "")).strip().lower()
            pred_text = str(row.get("pred_binary_text", "")).strip().lower()
            pred_label = str(row.get("pred_label", "")).strip().lower()
            if pred_binary == "1" or "恶意" in pred_text or (pred_label and pred_label not in ("benign", "normal", "unknown")):
                binary_malicious_count += 1
            elif pred_binary == "0" or "良性" in pred_text or "正常" in pred_text or pred_label in ("benign", "normal"):
                binary_benign_count += 1

            true_binary = str(row.get("true_binary", "")).strip().lower()
            true_text = str(row.get("true_binary_text", "")).strip().lower()
            true_label = str(row.get("true_label", "")).strip().lower()
            pcap_rel = str(row.get("pcap_rel", "")).strip().lower()
            true_source = " ".join([true_binary, true_text, true_label, pcap_rel])
            if true_binary == "1" or "恶意" in true_source or "malware" in true_source:
                binary_true_malicious_count += 1
            elif true_binary == "0" or "良性" in true_source or "正常" in true_source or "benign" in true_source:
                binary_true_benign_count += 1

            if max_rows is None or len(rows) < max_rows:
                rows.append(row)
    benign_count = max(total_rows - alarm_count, 0)
    st = csv_path.stat()
    multiclass_final = (
        _read_multiclass_final(csv_path.parent)
        if mode == "multiclass"
        else []
    )
    if mode == "multiclass" and not multiclass_final:
        multiclass_final = _extract_multiclass_final_labels(csv_path)
    category_counts: dict[str, int] = {}
    if mode == "multiclass" and multiclass_final:
        for item in multiclass_final:
            lbl = str(item.get("final_label", "unknown"))
            category_counts[lbl] = category_counts.get(lbl, 0) + 1
        pcap_count = len(multiclass_final)
        benign_count = sum(1 for item in multiclass_final if str(item.get("final_label", "")).lower() == "benign")
        alarm_count = max(pcap_count - benign_count, 0)
    else:
        pcap_count = total_rows
    summary = {
        "filename": csv_path.name,
        "size_bytes": st.st_size,
        "size_human": _human_size(st.st_size),
        "mtime": st.st_mtime,
        "mtime_text": __import__("datetime").datetime.fromtimestamp(st.st_mtime).strftime("%Y-%m-%d %H:%M:%S"),
        "total_batches": 1 if total_rows > 0 else 0,
        "total_rows": total_rows,
        "alarm_count": alarm_count,
        "benign_count": benign_count,
        "alarm_rate": round((alarm_count / pcap_count * 100), 2) if pcap_count else 0,
        "mode": mode,
        "task": task,
        "multiclass_final": multiclass_final,
        "category_counts": category_counts,
        "pcap_count": pcap_count,
        "detected_category_count": len(category_counts),
        "binary_benign_count": binary_benign_count,
        "binary_malicious_count": binary_malicious_count,
        "binary_true_benign_count": binary_true_benign_count,
        "binary_true_malicious_count": binary_true_malicious_count,
    }
    return columns, rows, summary


@app.route("/api/alarms/summary", methods=["GET"])
def alarms_summary():
    jid, csv_path = _read_result_csv()
    if not jid or not csv_path:
        return jsonify({"ok": False, "error": "暂无检测结果，请先在 HTTP 隧道检测页面运行一次并生成 CSV。"}), 404
    columns, _, summary = _csv_rows_and_summary(csv_path, max_rows=0)
    history = _read_detection_history(100)
    return jsonify(
        {
            "ok": True,
            "job_id": jid,
            "columns": columns,
            "summary": summary,
            "download_path": f"/api/download/{jid}/http_detect_result.csv",
            "history": history,
        }
    )


@app.route("/api/logs/recent", methods=["GET"])
def recent_logs():
    history = _read_detection_history(100)
    if not history:
        return jsonify({"ok": False, "error": "暂无检测日志，请先运行一次检测。"}), 404
    normal_count = sum(1 for item in history if str(item.get("status", "")) == "正常")
    abnormal_count = len(history) - normal_count
    file_count = sum(int(item.get("count", 0) or 0) for item in history)
    return jsonify(
        {
            "ok": True,
            "summary": {
                "total_logs": len(history),
                "normal_count": normal_count,
                "abnormal_count": abnormal_count,
                "file_count": file_count,
            },
            "logs": history,
        }
    )


@app.route("/api/alarms/detail", methods=["GET"])
def alarms_detail():
    jid, csv_path = _read_result_csv()
    if not jid or not csv_path:
        return jsonify({"ok": False, "error": "暂无检测结果，请先运行一次检测。"}), 404
    filter_name = request.args.get("filter", "all").strip().lower()
    if filter_name not in ("all", "alarms", "benign"):
        return jsonify({"ok": False, "error": "filter 必须是 all / alarms / benign"}), 400

    columns, all_rows, summary = _csv_rows_and_summary(csv_path, max_rows=None)
    if filter_name == "alarms":
        rows = [r for r in all_rows if _row_is_alarm(r)]
    elif filter_name == "benign":
        rows = [r for r in all_rows if not _row_is_alarm(r)]
    else:
        rows = all_rows

    preferred = [
        "csv_record_type",
        "eval_result",
        "task",
        "mode",
        "true_label",
        "pred_label",
        "pred_confidence",
        "true_binary_text",
        "pred_binary_text",
        "malicious_score",
        "pcap_rel",
        "window_index",
        "src_ip",
        "dst_ip",
        "src_port",
        "dst_port",
        "method",
        "host",
        "host_header",
        "url_path",
        "payload_len",
    ]
    display_columns = [c for c in preferred if c in columns]
    if not display_columns:
        display_columns = columns[:20]

    preview_rows = [{c: r.get(c, "") for c in display_columns} for r in rows[:200]]
    return jsonify(
        {
            "ok": True,
            "job_id": jid,
            "filter": filter_name,
            "columns": display_columns,
            "rows": preview_rows,
            "preview_count": len(preview_rows),
            "matched_count": len(rows),
            "summary": summary,
            "download_path": f"/api/download/{jid}/http_detect_result.csv",
        }
    )


@app.route("/api/download/<job_id>/<path:filename>", methods=["GET"])
def download(job_id: str, filename: str):
    job_dir = _safe_job_dir(job_id)
    if not job_dir or not job_dir.is_dir():
        return jsonify({"error": "任务不存在"}), 404
    # 仅允许下载结果 CSV
    if filename != "http_detect_result.csv":
        return jsonify({"error": "禁止下载该文件"}), 403
    path = (job_dir / filename).resolve()
    try:
        path.relative_to(job_dir.resolve())
    except ValueError:
        return jsonify({"error": "路径非法"}), 400
    if not path.is_file():
        return jsonify({"error": "文件不存在"}), 404
    return send_file(
        path,
        as_attachment=True,
        download_name="http_tunnel_detect_result.csv",
        mimetype="text/csv",
    )


def main():
    UPLOAD_ROOT.mkdir(parents=True, exist_ok=True)
    DATASET_ROOT.mkdir(parents=True, exist_ok=True)
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    try:
        import sklearn

        sk_file = sklearn.__file__ or ""
        if "hb_pkgs" in sk_file:
            print("[WARN] sklearn 来自 hb_pkgs，与 tools_multiclass_model.pt 不兼容。")
            print("       请执行: venv/bin/python3 -m pip install 'scikit-learn>=1.3.1,<1.4' 'numpy<2'")
        elif sklearn.__version__.startswith("1.8") or sklearn.__version__.startswith("1.7"):
            print(f"[WARN] sklearn {sklearn.__version__} 可能与已保存模型不兼容，建议使用 1.3.x")
    except ImportError:
        print("[WARN] venv 未安装 scikit-learn，多分类推理将失败。")
        print("       请执行: venv/bin/python3 -m pip install -r front/requirements-server.txt")
    print(f"[*] 项目根目录: {ROOT}")
    print(f"[*] 监听 http://127.0.0.1:8765  （Ctrl+C 退出）")
    app.run(host="127.0.0.1", port=8765, debug=False, threaded=True)


if __name__ == "__main__":
    main()
