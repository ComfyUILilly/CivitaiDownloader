r"""Civitai download queue watcher.

Muse appends entries to download_queue.yml next to this script.
This script watches the file, downloads each pending entry to its
destination, verifies size/SHA256 when given, appends prepared YAML
blocks to config files, and marks entries done/failed in the queue.

Queue entry example:
- name: Sakuramochi Blend Anima V2
  url: https://civitai.com/api/download/models/3467809?fileId=3371387
  dest: 'D:\models\diffusion_models\Anime\Sakuramochi Blend Anima V2.safetensors'
  size_bytes: 4184308736
  sha256: 10F712CC...
  status: pending
  sample_images:  # optional, up to 10; saved to samples/<name>/001.jpeg...
    - https://image.civitai.com/.../width=512/123.jpeg
  append:
    - path: 'Y:\ComfyU-auto-script_data\Anime\checkpoint\checkpoint.yml'
      marker: "'Sakuramochi Blend Anima V2':"
      text: |
        'Sakuramochi Blend Anima V2': # 3
          weight: 3
          ...
    - path: 'Y:\ComfyU-auto-script_data\Anime\sha256_diffusion_models.yml'
      marker: 'Sakuramochi Blend Anima V2:'
      text: 'Sakuramochi Blend Anima V2: 10F712CC...'

Optional API token: put it in civitai_token.txt next to this script.
It is sent as an Authorization header for gated downloads.
"""

import hashlib
import os
import re
import shutil
import sys
import time
import urllib.request
import urllib.error

try:
    import yaml
except ImportError:
    print("PyYAML이 필요합니다. pip install pyyaml")
    sys.exit(1)

BASE = os.path.dirname(os.path.abspath(__file__))
QUEUE = os.path.join(BASE, "download_queue.yml")
TOKEN_FILE = os.path.join(BASE, "civitai_token.txt")
SAMPLES_DIR = os.path.join(BASE, "samples")
POLL_SECONDS = 5
CHUNK = 1024 * 1024


def log(msg):
    print(time.strftime("[%H:%M:%S]"), msg, flush=True)


def load_queue():
    if not os.path.exists(QUEUE):
        return []
    with open(QUEUE, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f)
    return data or []


SEEN = set()


def save_queue(entries):
    # Merge entries appended to the file while a download was running,
    # so they are not lost when this process rewrites the queue.
    # Entries this process has already seen but that are no longer in
    # the list were removed on purpose, so do not resurrect them.
    try:
        on_disk = load_queue()
    except Exception:
        on_disk = []
    known = {(e.get("name"), e.get("url")) for e in entries}
    for e in on_disk:
        key = (e.get("name"), e.get("url"))
        if key not in known and key not in SEEN:
            entries.append(e)
    tmp = QUEUE + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        yaml.safe_dump(entries, f, allow_unicode=True, sort_keys=False)
    os.replace(tmp, QUEUE)


def token():
    if os.path.exists(TOKEN_FILE):
        with open(TOKEN_FILE, "r", encoding="utf-8") as f:
            return f.read().strip()
    return ""


def sha256_of(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(CHUNK), b""):
            h.update(chunk)
    return h.hexdigest().upper()


def download(url, dest, expected_size=None):
    part = dest + ".part"
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    done = os.path.getsize(part) if os.path.exists(part) else 0
    if expected_size and done and abs(done - expected_size) <= 1024 * 1024:
        os.replace(part, dest)
        return
    headers = {"User-Agent": "Mozilla/5.0"}
    tok = token()
    if tok:
        headers["Authorization"] = "Bearer " + tok
    if done:
        headers["Range"] = f"bytes={done}-"
    req = urllib.request.Request(url, headers=headers)
    with urllib.request.urlopen(req) as resp:
        if done and resp.status != 206:
            done = 0
        total = expected_size
        length = resp.headers.get("Content-Length")
        if length:
            total = done + int(length)
        mode = "ab" if done else "wb"
        last = 0
        with open(part, mode) as f:
            while True:
                chunk = resp.read(CHUNK)
                if not chunk:
                    break
                f.write(chunk)
                done += len(chunk)
                if total and done - last >= 50 * 1024 * 1024:
                    last = done
                    log(f"  {done / 1048576:.0f} / {total / 1048576:.0f} MB ({done * 100 // total}%)")
    with open(part, "rb") as f:
        head = f.read(64).lower()
    if b"<!doctype" in head or b"<html" in head:
        os.remove(part)
        raise RuntimeError("로그인 페이지가 받아짐 (토큰 확인 필요)")
    # sizeKB is rounded, so allow a small tolerance; SHA256 is the real check.
    if expected_size and abs(os.path.getsize(part) - expected_size) > 1024 * 1024:
        raise RuntimeError(
            f"크기 불일치: {os.path.getsize(part)} != {expected_size} (이어받기 위해 .part 유지)"
        )
    os.replace(part, dest)


def append_blocks(entry):
    for block in entry.get("append") or []:
        path = block["path"]
        text = block["text"]
        marker = block.get("marker", "")
        existing = ""
        if os.path.exists(path):
            with open(path, "r", encoding="utf-8", errors="ignore") as f:
                existing = f.read()
        if marker and marker in existing:
            log(f"  이미 있음, 건너뜀: {path} ({marker})")
            continue
        with open(path, "a", encoding="utf-8") as f:
            if existing and not existing.endswith("\n"):
                f.write("\n")
            f.write(text)
            if not text.endswith("\n"):
                f.write("\n")
        log(f"  추가함: {path}")


def download_samples(entry):
    """Save up to 10 sample images to samples/<name>/001.jpeg etc.

    Best effort only: a failed sample never fails the main download.
    """
    urls = entry.get("sample_images") or []
    if not urls:
        return
    name = entry.get("name", "unknown")
    safe = re.sub(r'[<>:"/\\|?*]', "_", str(name)).strip().rstrip(".") or "unknown"
    folder = os.path.join(SAMPLES_DIR, safe)
    try:
        os.makedirs(folder, exist_ok=True)
    except Exception as e:
        log(f"  샘플 폴더 생성 실패: {e}")
        return
    saved = 0
    for i, url in enumerate(urls[:10], 1):
        ext = os.path.splitext(str(url).split("?")[0])[1].lower()
        if ext not in (".jpeg", ".jpg", ".png", ".webp", ".gif"):
            ext = ".jpeg"
        dest = os.path.join(folder, f"{i:03d}{ext}")
        if os.path.exists(dest) and os.path.getsize(dest) > 0:
            continue
        try:
            req = urllib.request.Request(
                url, headers={"User-Agent": "Mozilla/5.0"}
            )
            with urllib.request.urlopen(req) as resp:
                data = resp.read()
            if not data or data[:64].lower().find(b"<html") >= 0:
                raise RuntimeError("이미지가 아닌 응답")
            tmp = dest + ".part"
            with open(tmp, "wb") as f:
                f.write(data)
            os.replace(tmp, dest)
            saved += 1
        except Exception as e:
            log(f"  샘플 이미지 {i} 실패 (무시): {e}")
        time.sleep(1)  # 사이트 차단 방지
    if saved:
        log(f"  샘플 이미지 {saved}장 저장: {folder}")


def check_disk(dest, size_bytes=None):
    drive = os.path.splitdrive(os.path.abspath(dest))[0] + os.sep
    total, used, free = shutil.disk_usage(drive)
    projected = used + (size_bytes or 0)
    if projected > total * 0.8:
        raise RuntimeError(
            f"하드 용량 80% 초과 예상: {drive} 사용 {used * 100 // total}%"
            f" (받으면 {projected * 100 // total}%)"
        )


def process(entry):
    name = entry.get("name", entry.get("dest", "?"))
    dest = entry["dest"]
    check_disk(dest, entry.get("size_bytes"))
    if os.path.exists(dest) and (
        not entry.get("size_bytes")
        or abs(os.path.getsize(dest) - entry["size_bytes"]) <= 1024 * 1024
    ):
        log(f"{name}: 이미 있음")
    else:
        log(f"{name}: 다운로드 시작 -> {dest}")
        download(entry["url"], dest, entry.get("size_bytes"))
        log(f"{name}: 다운로드 완료 ({os.path.getsize(dest) / 1048576:.1f} MB)")
    if entry.get("sha256"):
        actual = sha256_of(dest)
        if actual != entry["sha256"].upper():
            raise RuntimeError(f"SHA256 불일치: {actual}")
        log(f"{name}: SHA256 확인됨")
    append_blocks(entry)
    try:
        download_samples(entry)
    except Exception as e:
        log(f"{name}: 샘플 이미지 저장 실패 (무시): {e}")


def main():
    log(f"큐 감시 시작: {QUEUE}")
    log("종료하려면 Ctrl+C")
    while True:
        try:
            entries = load_queue()
        except Exception as e:
            log(f"큐 읽기 실패: {e}")
            time.sleep(POLL_SECONDS)
            continue
        SEEN.update((e.get("name"), e.get("url")) for e in entries)
        # One entry per pass, reloading the queue each time, so a
        # priority entry added mid-run jumps ahead of ordinary pending
        # entries (the download already running is not interrupted).
        pending = [
            e for e in entries if e.get("status") not in ("done", "failed")
        ]
        if not pending:
            time.sleep(POLL_SECONDS)
            continue
        pending.sort(key=lambda e: 0 if e.get("priority") else 1)
        entry = pending[0]
        try:
            process(entry)
            entry["status"] = "done"
            entry.pop("error", None)
        except Exception as e:
            entry["status"] = "failed"
            entry["error"] = str(e)
            log(f"{entry.get('name', '?')}: 실패 - {e}")
        save_queue(entries)
        time.sleep(10)  # 사이트 차단 방지: 한 번에 하나씩, 간격 두고


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        log("종료")
