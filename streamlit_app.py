import base64
import html
import json
import re
import tempfile
import time
from urllib.parse import parse_qs, urlparse

import requests
import streamlit as st
import yt_dlp
from deep_translator import GoogleTranslator
from deep_translator.exceptions import TooManyRequests
from youtube_transcript_api import YouTubeTranscriptApi


def get_video_id(url):
    url = url.strip()
    if re.fullmatch(r"[\w-]{11}", url):
        return url
    u = urlparse(url if "://" in url else "https://" + url)
    host = (u.hostname or "").lower()
    parts = u.path.strip("/").split("/")
    vid = ""
    if host == "youtu.be":
        vid = parts[0]
    elif host == "youtube.com" or host.endswith((".youtube.com", "youtube-nocookie.com")):
        if parts[0] in ("shorts", "embed", "live", "v") and len(parts) > 1:
            vid = parts[1]
        else:
            vid = parse_qs(u.query).get("v", [""])[0]
    if not re.fullmatch(r"[\w-]{11}", vid):
        raise ValueError("Link YouTube không hợp lệ.")
    return vid


def clean(items):
    """items: các cặp (start, text). Bỏ thẻ định dạng và dòng trống."""
    result = []
    for start, text in items:
        text = html.unescape(re.sub(r"<[^>]+>", "", text))
        text = re.sub(r">{2,}", " ", text)  # bỏ dấu >> báo đổi người nói
        text = " ".join(text.split())
        if text:
            result.append({"start": round(float(start), 2), "text": text})
    return result


# Cách 1: youtube-transcript-api
def by_transcript_api(vid):
    items = list(YouTubeTranscriptApi().list(vid))
    if not items:
        raise RuntimeError("Video không có phụ đề")
    base = lambda t: t.language_code.split("-")[0]
    # Phụ đề tự động cho biết ngôn ngữ nói trong video
    auto = [t for t in items if t.is_generated]
    if auto:
        lang = base(auto[0])
    else:
        codes = [base(t) for t in items]
        lang = next((c for c in ("en", "vi") if c in codes), codes[0])
    chosen = sorted((t for t in items if base(t) == lang), key=lambda t: t.is_generated)[0]
    return clean((x.start, x.text) for x in chosen.fetch()), lang


# Cách 2: yt-dlp
def by_ytdlp(vid):
    opts = {"skip_download": True, "quiet": True, "ignore_no_formats_error": True}
    with yt_dlp.YoutubeDL(opts) as ydl:
        info = ydl.extract_info(f"https://www.youtube.com/watch?v={vid}", download=False)
        manual = info.get("subtitles") or {}
        auto = info.get("automatic_captions") or {}
        orig = next((k for k in auto if k.endswith("-orig")), "")
        lang = (orig or info.get("language") or "").split("-")[0]
        if not lang:
            codes = [k.split("-")[0] for k in manual if k != "live_chat"]
            lang = next((c for c in ("en", "vi") if c in codes), codes[0] if codes else "")
        keys = [(manual, k) for k in manual if k.split("-")[0] == lang]
        keys += [(auto, k) for k in (orig, lang) if k in auto]
        for tracks, key in keys:
            for f in tracks[key]:
                if f.get("ext") != "json3" or "tlang=" in f.get("url", ""):
                    continue
                data = json.loads(ydl.urlopen(f["url"]).read())
                subs = clean(
                    (e.get("tStartMs", 0) / 1000,
                     "".join(x.get("utf8", "") for x in e.get("segs", [])))
                    for e in data.get("events", [])
                )
                if subs:
                    return subs, lang
    raise RuntimeError("Không tìm thấy phụ đề gốc")


# Cách 3: tải âm thanh rồi nhận dạng bằng Whisper (chạy trên máy)
def by_whisper(vid, model_size):
    from faster_whisper import WhisperModel

    with tempfile.TemporaryDirectory() as tmp:
        opts = {"format": "bestaudio/best", "outtmpl": f"{tmp}/audio.%(ext)s", "quiet": True}
        with yt_dlp.YoutubeDL(opts) as ydl:
            info = ydl.extract_info(f"https://www.youtube.com/watch?v={vid}")
            path = ydl.prepare_filename(info)
        model = WhisperModel(model_size, device="cpu", compute_type="int8")
        segments, meta = model.transcribe(path, vad_filter=True)
        return clean((x.start, x.text) for x in segments), meta.language


def get_subtitles(vid, use_whisper, model_size, log):
    methods = [("youtube-transcript-api", by_transcript_api), ("yt-dlp", by_ytdlp)]
    if use_whisper:
        methods.append(("Whisper", lambda v: by_whisper(v, model_size)))
    errors = []
    for name, func in methods:
        log(f"Đang thử {name}...")
        try:
            subs, lang = func(vid)
            if subs:
                return subs, lang, name
            errors.append(f"{name}: phụ đề rỗng")
        except Exception as e:
            errors.append(f"{name}: {str(e).strip()[:250]}")
    raise RuntimeError("Không lấy được phụ đề.\n\n- " + "\n- ".join(errors))


def google_lines(translator, lines):
    """Dịch một nhóm dòng bằng một yêu cầu, có giãn nhịp và thử lại khi bị chặn."""
    for wait in (5, 15, None):
        time.sleep(1)  # tối đa khoảng 1 yêu cầu mỗi giây
        try:
            out = (translator.translate("\n".join(lines)) or "").split("\n")
            break
        except TooManyRequests:
            if wait is None:
                raise
            time.sleep(wait)
    if len(out) == len(lines):
        return out
    if len(lines) == 1:
        return [" ".join(out)]
    half = len(lines) // 2  # lệch dòng: chia đôi thay vì gọi từng dòng
    return google_lines(translator, lines[:half]) + google_lines(translator, lines[half:])


def by_google(texts, source, target, bar):
    translator = GoogleTranslator(source="auto", target=target)
    batches, batch, size = [], [], 0
    for text in texts:
        if batch and size + len(text) > 4000:
            batches.append(batch)
            batch, size = [], 0
        batch.append(text)
        size += len(text) + 1
    if batch:
        batches.append(batch)
    result = []
    for i, batch in enumerate(batches, 1):
        result += google_lines(translator, batch)
        bar.progress(i / len(batches), "Đang dịch bằng Google...")
    return result


def install_argos(source, target):
    """Tải gói ngôn ngữ (chỉ lần đầu). Cặp không có sẵn thì đi vòng qua tiếng Anh."""
    import argostranslate.package as package

    installed = {(p.from_code, p.to_code) for p in package.get_installed_packages()}
    if (source, target) in installed:
        return
    package.update_package_index()
    available = {(p.from_code, p.to_code): p for p in package.get_available_packages()}
    if (source, target) in available:
        pairs = [(source, target)]
    else:
        pairs = [x for x in ((source, "en"), ("en", target)) if x[0] != x[1]]
    for pair in pairs:
        if pair in installed:
            continue
        if pair not in available:
            raise RuntimeError(f"Argos không hỗ trợ cặp {pair[0]} → {pair[1]}")
        package.install_from_path(available[pair].download())


def by_argos(texts, source, target, bar):
    """Gọi thẳng mô hình của Argos, bỏ qua bước tách câu (Stanza) gây lỗi với PyTorch mới."""
    import ctranslate2
    import argostranslate.package as package

    bar.progress(0.0, "Đang chuẩn bị Argos (lần đầu phải tải gói ngôn ngữ)...")
    install_argos(source, target)
    models = {(p.from_code, p.to_code): p for p in package.get_installed_packages()}
    pairs = [(source, target)] if (source, target) in models else [(source, "en"), ("en", target)]
    pairs = [x for x in pairs if x[0] != x[1]]

    result = list(texts)
    for step, pair in enumerate(pairs):
        pkg = models[pair]
        model = ctranslate2.Translator(str(pkg.package_path / "model"), device="cpu")
        prefix = pkg.target_prefix
        for i in range(0, len(result), 32):  # mỗi lần 32 dòng phụ đề
            tokens = [pkg.tokenizer.encode(t) for t in result[i:i + 32]]
            outputs = model.translate_batch(
                tokens,
                target_prefix=[[prefix]] * len(tokens) if prefix else None,
                replace_unknowns=True,
                beam_size=4,
            )
            for j, out in enumerate(outputs):
                line = pkg.tokenizer.decode(out.hypotheses[0])
                if prefix and line.startswith(prefix):
                    line = line[len(prefix):]
                result[i + j] = line.strip()
            done = (step + min(i + 32, len(result)) / len(result)) / len(pairs)
            bar.progress(done, "Đang dịch trên máy bằng Argos...")
    return result


def translate(subs, source, target, engine):
    texts = [x["text"] for x in subs]
    bar = st.progress(0.0, "Đang dịch...")
    if source == target:
        result = texts
    elif engine == "Argos (trên máy)":
        result = by_argos(texts, source, target, bar)
    else:
        try:
            result = by_google(texts, source, target, bar)
        except Exception as e:
            if engine == "Google":
                raise
            st.warning(f"Google Dịch lỗi, chuyển sang Argos. ({str(e)[:150]})")
            result = by_argos(texts, source, target, bar)
    for item, line in zip(subs, result):
        item["textdich"] = (line or item["text"]).strip()


def upload_github(repo, token, branch, path, content):
    url = f"https://api.github.com/repos/{repo}/contents/{path}"
    headers = {"Authorization": f"Bearer {token}", "Accept": "application/vnd.github+json"}
    params = {"ref": branch} if branch else {}
    old = requests.get(url, headers=headers, params=params, timeout=30)
    if old.status_code not in (200, 404):
        raise RuntimeError(f"GitHub {old.status_code}: {old.json().get('message')}")
    body = {
        "message": f"Cập nhật {path}",
        "content": base64.b64encode(content.encode("utf-8")).decode(),
    }
    if branch:
        body["branch"] = branch
    if old.status_code == 200:  # file đã có: cần sha để ghi đè
        body["sha"] = old.json()["sha"]
    r = requests.put(url, headers=headers, json=body, timeout=60)
    if r.status_code not in (200, 201):
        hint = " (kiểm tra tên repo, nhánh và quyền của token)" if r.status_code in (401, 403, 404) else ""
        raise RuntimeError(f"Tải lên GitHub lỗi {r.status_code}: {r.json().get('message')}{hint}")
    return r.json()["content"]["html_url"]


def secret(name):
    try:
        return st.secrets.get(name, "")
    except Exception:
        return ""


st.set_page_config(page_title="Phụ đề YouTube")
st.title("Lấy phụ đề YouTube và lưu lên GitHub")

with st.sidebar:
    st.header("GitHub")
    repo = st.text_input("Repo (chủ_sở_hữu/tên_repo)", secret("GITHUB_REPO")).strip()
    token = st.text_input("Token", secret("GITHUB_TOKEN"), type="password").strip()
    branch = st.text_input("Nhánh (trống = mặc định)", secret("GITHUB_BRANCH")).strip()
    st.header("Whisper")
    use_whisper = st.checkbox("Dùng Whisper nếu video không có phụ đề")
    model_size = st.selectbox("Model", ["tiny", "base", "small", "medium"], index=2)

query_url = st.query_params.get("url", "")  # trang index.html gửi link qua ?url=
url = st.text_input("Link YouTube", query_url)
AUTO = "Tự động (video tiếng Việt → Anh, còn lại → Việt)"
choice = st.radio("Dịch sang", [AUTO, "Tiếng Việt", "Tiếng Anh"])
engine = st.selectbox("Bộ dịch", ["Tự động (Google, lỗi thì Argos)", "Google", "Argos (trên máy)"])

clicked = st.button("Lấy phụ đề và tải lên", type="primary")
auto_run = bool(query_url) and st.session_state.get("done_url") != query_url
if clicked or auto_run:
    st.session_state["done_url"] = query_url  # chỉ tự chạy một lần cho mỗi link
    try:
        vid = get_video_id(url)
        if not repo or not token:
            raise ValueError("Chưa nhập repo hoặc token GitHub.")
        with st.status("Đang xử lý...") as status:
            subs, source, method = get_subtitles(vid, use_whisper, model_size, st.write)
            st.write(f"Đã lấy {len(subs)} dòng ({source}) bằng {method}.")
            if choice == AUTO:
                target = "en" if source == "vi" else "vi"
            else:
                target = "vi" if choice == "Tiếng Việt" else "en"
            translate(subs, source, target, engine)
            content = json.dumps(subs, ensure_ascii=False, indent=4)
            st.session_state["file"] = (f"{vid}.json", content)
            st.write("Đang tải lên GitHub...")
            link = upload_github(repo, token, branch, f"Sub/{vid}.json", content)
            status.update(label="Xong", state="complete")
        st.success("Đã hoàn thành")
        st.markdown(f"[Xem file trên GitHub]({link})")
    except Exception as e:
        st.error(f"Thất bại: {e}")

if "file" in st.session_state:
    name, content = st.session_state["file"]
    st.download_button(f"Tải {name} về máy", content, name, "application/json")
    st.json(content, expanded=False)


