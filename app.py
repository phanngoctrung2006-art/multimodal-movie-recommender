"""CineMatch – giao diện cục bộ cho mô hình đã lưu ở bước 18 của MovieKNN.ipynb.

Chạy bằng python app.py hoặc streamlit run app.py. Dữ liệu gốc chỉ được đọc.
"""
from __future__ import annotations

import json
import re
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Thread
from urllib.parse import urlsplit

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
PROCESSED = DATA / "processed"
MODEL_PATH = ROOT / "models" / "notebook" / "best_model.pkl"
LIKE, TOP = 4.0, 10
GENRES = {
    "Action": "Hành động", "Adventure": "Phiêu lưu", "Animation": "Hoạt hình",
    "Children": "Gia đình", "Comedy": "Hài", "Crime": "Tội phạm",
    "Documentary": "Tài liệu", "Drama": "Chính kịch", "Fantasy": "Kỳ ảo",
    "Film-Noir": "Phim noir", "Horror": "Kinh dị", "IMAX": "IMAX",
    "Musical": "Nhạc kịch", "Mystery": "Bí ẩn", "Romance": "Tình cảm",
    "Sci-Fi": "Khoa học viễn tưởng", "Thriller": "Giật gân", "War": "Chiến tranh",
    "Western": "Cao bồi",
}
FEATURES = {
    109487: "Khi Trái Đất dần trở nên cằn cỗi, một nhóm phi hành gia băng qua hố sâu vũ trụ để tìm mái nhà mới cho nhân loại.",
    176371: "Một bí mật bị chôn vùi suốt ba thập kỷ dẫn sĩ quan K đến cuộc tìm kiếm Rick Deckard, người đã biến mất không dấu vết.",
    79132: "Dom Cobb có thể đánh cắp bí mật trong giấc mơ. Để trở về với các con, anh phải làm điều ngược lại: gieo một ý tưởng vào tâm trí người khác.",
}


def title_and_year(raw):
    """Chuyển cách ghi tên phim của MovieLens sang cách hiển thị thông thường."""
    name, _, year = raw.rpartition(" (")
    if not re.fullmatch(r"\d{4}\)", year):
        name, year = raw, ""
    name = re.sub(r" \(.+\)$", "", name)
    name = re.sub(r"^(.+), (The|An|A)$", r"\2 \1", name)
    return name, year[:4]


class MovieKNN:
    def __init__(self):
        # Chỉ đọc mô hình cục bộ do notebook của dự án tạo.
        saved = pd.read_pickle(MODEL_PATH)
        self.neighbors, self.similarity = saved["model"]
        self.pop = saved["pop"]
        self.profiles = saved["profiles"]
        # Chỉ số hàng trong mô hình khác với movieId của MovieLens.
        films = saved["movies"].reset_index(drop=True)
        self.ids = films.movieId.to_numpy(dtype=int)
        self.index = {int(mid): i for i, mid in enumerate(self.ids)}
        if self.neighbors.shape != self.similarity.shape or self.neighbors.shape != (len(films), saved["k"]):
            raise ValueError("Bảng láng giềng không khớp với danh mục phim.")
        descriptions = pd.read_csv(PROCESSED / "movies_clean.csv", keep_default_na=False)
        self.overviews = descriptions.set_index("movieId").overview.to_dict()
        ratings = pd.concat(
            [pd.read_csv(PROCESSED / f"{part}.csv") for part in ("train", "val", "test")],
            ignore_index=True,
        ).sort_values(["timestamp", "movieId"])
        self.history = {
            int(uid): dict(zip(group.movieId, group.rating))
            for uid, group in ratings.groupby("userId")
        }
        stats = ratings.groupby("movieId").rating.agg(["mean", "count"]).reindex(self.ids).fillna(0)
        catalog = []
        for i, row in enumerate(films.itertuples()):
            name, year = title_and_year(row.title)
            catalog.append({
                "id": row.movieId, "title": name, "original": row.title, "year": year,
                "genres": [GENRES.get(g, g) for g in row.genres.split("|") if g],
                "avg": round(float(stats["mean"].iloc[i]), 3), "count": int(stats["count"].iloc[i]),
                "pop": int(self.pop[i]),
            })
        self.catalog = json.dumps({
            "movies": catalog, "users": sorted(map(int, self.profiles)),
            "features": [{"id": mid, "text": desc} for mid, desc in FEATURES.items() if mid in self.index],
            "k": int(saved["k"]), "weights": list(map(int, saved["weights"])),
            "dimensions": int(saved["dimensions"]), "name": saved["name"],
        }, ensure_ascii=False).encode()

    def details(self, mid):
        i = self.index[mid]
        return {
            "overview": FEATURES.get(mid) or self.overviews.get(mid, ""),
            "similar": [
                {"id": int(self.ids[j]), "sim": float(sim)}
                for j, sim in zip(self.neighbors[i], self.similarity[i])
            ],
        }

    def profile(self, uid, changes):
        """Áp dụng các đánh giá thử trên bản sao của lịch sử, không sửa hồ sơ gốc."""
        if type(uid) is not int or (uid and uid not in self.profiles):
            raise ValueError("Hồ sơ không tồn tại.")
        if not isinstance(changes, dict) or len(changes) > len(self.ids):
            raise ValueError("Danh sách đánh giá không hợp lệ.")
        history = self.history.get(uid, {}).copy()
        for key, rating in changes.items():
            mid = int(key)
            if (mid not in self.index or type(rating) not in (int, float)
                    or not 0.5 <= rating <= 5 or not (2.0 * rating).is_integer()):
                raise ValueError("Điểm phải từ 0,5 đến 5 sao, cách nhau 0,5 sao.")
            history.pop(mid, None)
            history[mid] = rating
        if uid and not changes:
            seen, liked, weights = self.profiles[uid]
        else:
            seen = np.array([self.index[mid] for mid in history], dtype=int)
            ratings = np.array(list(history.values()), dtype=float)
            liked = seen[ratings >= LIKE]
            weights = ratings[ratings >= LIKE] - 3
        return {
            "history": list(reversed(list(history.items()))), "liked": len(liked),
            "recommendations": self.recommend(seen, liked, weights),
        }

    def recommend(self, seen, liked, weights):
        """Xếp hạng giống bước 18.2, kèm từng khoản đóng góp cho Top 10."""
        scores = self.pop
        if len(liked):
            ids = self.neighbors[liked]
            sims = self.similarity[liked]
            votes = sims * weights[:, None]
            scores = np.bincount(ids.ravel(), weights=votes.ravel(), minlength=len(self.ids))
        order = np.lexsort((-self.pop, -scores))
        top = order[~np.isin(order, seen)][:TOP]
        results = []
        for j in top:
            reasons = []
            if len(liked):
                for row, col in zip(*np.where(ids == j)):
                    sim = float(sims[row, col])
                    reasons.append({
                        "id": int(self.ids[liked[row]]), "stars": float(weights[row] + 3),
                        "rank": int(col + 1), "sim": sim, "distance": 1 / sim - 1,
                        "vote": float(votes[row, col]),
                    })
                reasons.sort(key=lambda r: -r["vote"])
            results.append({"id": int(self.ids[j]), "score": float(scores[j]), "reasons": reasons})
        return results


class Handler(BaseHTTPRequestHandler):
    """Phục vụ đúng danh mục, ảnh và mô hình cục bộ, không mở thư mục dự án."""
    def log_request(self, code="-", size="-"):
        if code != 200:
            super().log_request(code, size)

    def reply(self, data, mime="application/json; charset=utf-8", status=200, cache=False):
        if not isinstance(data, bytes):
            data = json.dumps(data, ensure_ascii=False, allow_nan=False).encode()
        self.send_response(status)
        self.send_header("Content-Type", mime)
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Cache-Control", "public, max-age=86400" if cache else "no-store")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        path = urlsplit(self.path).path
        model = self.server.model
        if path == "/":
            return self.reply(PAGE.encode(), "text/html; charset=utf-8")
        if path == "/api/catalog":
            return self.reply(model.catalog)
        if path == "/backdrops.webp" and (DATA / "backdrops.webp").is_file():
            return self.reply((DATA / "backdrops.webp").read_bytes(), "image/webp", cache=True)
        match = re.fullmatch(r"/(posters|api/movie)/([0-9]{1,9})", path)
        if match and (mid := int(match[2])) in model.index:
            if match[1] == "api/movie":
                return self.reply(model.details(mid))
            poster = DATA / "posters" / f"{mid}.jpg"
            if poster.is_file():
                return self.reply(poster.read_bytes(), "image/jpeg", cache=True)
        self.reply({"error": "Không tìm thấy nội dung."}, status=404)

    def do_POST(self):
        if self.path != "/api/profile":
            return self.reply({"error": "Không có đường dẫn này."}, status=404)
        try:
            length = int(self.headers.get("Content-Length", 0))
            if not 0 < length <= 65536 or self.headers.get_content_type() != "application/json":
                raise ValueError
            payload = json.loads(self.rfile.read(length))
            result = self.server.model.profile(payload["user"], payload.get("ratings", {}))
        except (ValueError, KeyError, TypeError, OverflowError):
            return self.reply({"error": "Hãy kiểm tra lại hồ sơ và điểm đánh giá."}, status=400)
        self.reply(result)


def make_server(port):
    model = MovieKNN()
    server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    server.model = model
    return server


def streamlit_app():
    """Dùng cùng giao diện và cùng máy chủ mô hình khi chạy qua Streamlit trên máy cá nhân."""
    import streamlit as st
    import streamlit.components.v1 as components

    st.set_page_config(page_title="CineMatch", layout="wide", initial_sidebar_state="collapsed")

    @st.cache_resource
    def start():
        server = make_server(0)
        Thread(target=server.serve_forever, daemon=True).start()
        return server.server_port

    st.markdown("""<style>header,footer{display:none!important}
        .block-container{padding:0!important;max-width:100%!important}
        iframe{height:100dvh!important;display:block;border:0}</style>""", unsafe_allow_html=True)
    components.iframe(f"http://127.0.0.1:{start()}", height=900, scrolling=True)


PAGE = r"""<!doctype html>
<html lang="vi">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta name="theme-color" content="#0a0b0f">
<link rel="icon" href="data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 40 40'%3E%3Crect x='2' y='2' width='36' height='36' rx='11' fill='%23ff354d'/%3E%3Cpath fill='white' d='M16 11L30 20L16 29Z'/%3E%3C/svg%3E">
<title>CineMatch</title>
<style>
:root{color-scheme:dark;--bg:#0a0b0f;--panel:#17181f;--line:#ffffff20;--muted:#a6a7b2;--accent:#fa334c;--gold:#ffcb4c;--pad:clamp(24px,5%,114px);--gap:clamp(14px,1.45vw,26px);--cols:6;--head:76px}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:#f8f8fa;font:15px/1.5 "Segoe UI",Arial,sans-serif;-webkit-font-smoothing:antialiased}
body:has(dialog[open]){overflow:hidden}
input,select,button{font:inherit;color:inherit}
button,a{cursor:pointer;user-select:none;-webkit-tap-highlight-color:transparent}
button{border:0;padding:0;background:none}
a{text-decoration:none;color:inherit}
button:disabled{opacity:.45;cursor:default}
button:focus-visible,a:focus-visible,input:focus-visible,select:focus-visible{outline:2px solid #ff788a;outline-offset:3px}
svg{width:20px;height:20px;display:inline-block;vertical-align:middle;flex-shrink:0}
h1,h2,h3,p{margin:0}
h1,h2,h3{font-weight:700;line-height:1.2;letter-spacing:-.035em}
h1{font-size:clamp(30px,3vw,46px)}
h2{font-size:clamp(22px,1.85vw,32px)}
h3{font-size:19px}
[hidden]{display:none!important}
.muted,small{color:var(--muted)}
.red{color:var(--accent)}
.row,.btn,.round,.rating,.tag,.nav,.logo,.link,.actions{display:flex;align-items:center}
.row,.actions{gap:12px}
.between{justify-content:space-between}
.wrap{flex-wrap:wrap}
.btn,.round,.link,.nav a,.pill,.mini,.chip{transition:.16s ease}
.btn,.round{justify-content:center;gap:9px;background:#ffffff14;border:1px solid #ffffff24;font-weight:600}
.btn{border-radius:10px;min-height:46px;padding:0 21px;white-space:nowrap}
.round{width:40px;height:40px;flex-shrink:0;border-radius:50%}
.btn:hover,.round:hover,.chip:hover,.pill:hover{background:#ffffff26}
.primary{background:var(--accent);border-color:transparent;color:white}
.primary:hover{background:#ff4d62}
.link{color:#c2c3cc;font-size:14px;gap:5px;font-weight:500;white-space:nowrap}
.link:hover,.nav a:hover{color:white}
.link svg{width:16px}
.saved svg{fill:currentColor}
.top{background:rgba(10,11,15,.97);position:sticky;z-index:5;top:0}
.bar{height:var(--head);display:flex;align-items:center;gap:clamp(22px,3.6vw,72px);padding:0 var(--pad);max-width:2000px;margin:auto}
.logo{font-size:25px;font-weight:800;letter-spacing:-1.2px;gap:9px}
.logo svg{width:36px;height:38px}
.nav{height:100%;gap:clamp(21px,2.15vw,38px);color:#bdbec7;white-space:nowrap;font-weight:500}
.nav a{position:relative;display:flex;align-items:center;height:100%}
.nav .active{color:#fff;font-weight:650}
.nav .active:after{content:"";position:absolute;height:3px;border-radius:9px;background:var(--accent);bottom:0;width:100%}
.tools{margin-left:auto;display:flex;align-items:center;gap:clamp(15px,2vw,32px)}
.search{display:flex;align-items:center;position:relative;width:clamp(194px,19vw,330px);height:40px;gap:10px;background:#18191f;border:1px solid var(--line);border-radius:24px;padding:0 14px;color:#aaaab5}
.search:focus-within{border-color:#7b7c89}
.search input{min-width:0;width:100%;background:transparent;border:0;outline:none;font-size:14px;padding:0}
.search input::placeholder{color:#999aa6}
.search input::-webkit-search-cancel-button{display:none}
.search svg{width:18px}
kbd{font:13px Arial;color:#a4a5af;border:1px solid #ffffff2e;padding:2px 6px;border-radius:5px}
#searchList{position:absolute;top:calc(100% + 12px);right:0;background:var(--panel);border:1px solid var(--line);padding:8px;border-radius:14px;min-width:350px;box-shadow:0 20px 55px #000b;max-height:70vh;overflow-y:auto}
#searchList .link{padding:10px;color:white;width:100%}
#account{gap:9px;white-space:nowrap;font-weight:600;font-size:14px}
#account>svg{width:16px;color:#b2b2b9}
.avatar{display:grid;place-items:center;width:36px;height:36px;flex:none;border-radius:50%;font-size:15px;background:linear-gradient(145deg,#ff8a6c,#ed3654)}
.avatar svg{width:36px;height:36px}
main{max-width:2000px;margin:auto;min-height:75vh}
.hero{position:relative;display:flex;align-items:center;min-height:clamp(418px,32vw,595px);isolation:isolate;overflow:hidden;background:#10131b}
.art,.hero:after{position:absolute;inset:0;z-index:-1}
.art{background-image:url('/backdrops.webp');background-position:71% var(--slide);background-size:auto 303%;background-repeat:no-repeat}
.hero:after{content:"";background:linear-gradient(0deg,var(--bg) 0%,#0a0b0f8c 13%,transparent 43%),linear-gradient(90deg,#090b10f5 0%,#090b10bf 28%,#090b1040 55%,transparent 72%)}
.heroCopy{padding:42px var(--pad) 64px;width:100%}
.eyebrow{display:flex;align-items:center;gap:10px;color:#ff5366;text-transform:uppercase;font-size:12px;font-weight:700;letter-spacing:2.2px}
.eyebrow:before{content:"";height:2px;background:var(--accent);width:28px}
.hero h1{font-size:clamp(53px,5.6vw,100px);font-weight:700;letter-spacing:-.04em;line-height:1.1;margin:12px 0 17px}
.hero h1.long{font-size:clamp(43px,4.5vw,85px)}
.meta{display:flex;align-items:center;gap:13px;color:#e4e4eb;font-size:14px;flex-wrap:wrap}
.meta i,.cap i{width:4px;height:4px;border-radius:50%;background:#ffffff73;flex-shrink:0}
.rating{gap:5px;color:white;font-weight:600}
.rating svg,.ratingText svg{width:17px;height:17px;color:var(--gold);fill:currentColor;stroke-width:1}
.rating small{font-weight:400;margin-left:-3px;color:#bfbfc7;font-size:13px}
.tag{border:1px solid #ffffff54;border-radius:5px;padding:2px 6px;font-weight:700;font-size:11px;letter-spacing:.5px;color:#eeeff4}
.heroCopy p{font-size:clamp(15px,1.12vw,19px);color:#d2d2d9;line-height:1.6;max-width:min(44%,550px);margin:18px 0 26px}
.hero .btn{height:48px;padding:0 23px}
.glass,.controls .round{background:#22273199;backdrop-filter:blur(12px)}
.controls{position:absolute;right:var(--pad);bottom:13%;gap:16px}
.controls .round{border-color:#ffffff55}
.dots{gap:6px}
.dot{padding:13px 0}
.dot:before{content:"";display:block;width:8px;height:8px;background:#ffffff75;border-radius:4px;transition:.2s}
.dot.current:before{background:var(--accent);width:25px}
.shelf{padding:22px var(--pad) 17px;position:relative}
.hero+.shelf{margin-top:-1px;padding-top:9px}
.sectionHead{margin-bottom:20px;gap:12px}
.sectionHead h2{display:flex;align-items:center;gap:11px}
.sectionHead h2 svg{width:26px;height:26px;color:var(--accent)}
.grid,.rail{display:grid;gap:28px var(--gap);grid-template-columns:repeat(var(--cols),minmax(0,1fr))}
.rail{grid-auto-flow:column;grid-template-columns:none;grid-auto-columns:calc((100% - (var(--cols) - 1) * var(--gap)) / var(--cols));overflow-x:auto;scroll-snap-type:x mandatory;scrollbar-width:none;margin:0 -4px;padding:3px 4px;scroll-padding:4px}
.rail::-webkit-scrollbar{display:none}
.railWrap{position:relative}
.railBtn{position:absolute;top:40%;z-index:1;background:#20212aec;box-shadow:0 3px 15px #0008;opacity:0}
.railWrap:hover .railBtn,.railBtn:focus-visible{opacity:1}
.railBtn:hover{background:#353640}
.prev{left:0;transform:translate(-50%,-50%)}
.next{right:0;transform:translate(50%,-50%)}
.card{position:relative;min-width:0;scroll-snap-align:start}
.cardOpen{width:100%;display:block;text-align:left}
.poster{aspect-ratio:2/3;display:block;position:relative;border-radius:12px;overflow:hidden;background:linear-gradient(135deg,#272832,#17181e)}
.poster img,.detailImg,.mini img{width:100%;height:100%;object-fit:cover;display:block}
.poster img{transition:transform .32s ease}
.cardOpen:hover img{transform:scale(1.055)}
.badge,.save{position:absolute;display:flex;align-items:center;justify-content:center;background:#0b0c10cc;backdrop-filter:blur(8px);color:white;border:1px solid #ffffff20;font-size:12px}
.save{width:31px;height:31px;border-radius:50%;top:10px;right:10px;transition:.2s}
.save:hover,.save.saved{background:var(--accent)}
.save svg{width:16px;height:16px}
.badge{bottom:9px;left:9px;border-radius:6px;font-weight:600;padding:4px 8px;gap:4px}
.badge svg{height:13px;width:13px}
.name,.cap,.cut{overflow:hidden;white-space:nowrap;text-overflow:ellipsis}
.name{display:block;font-size:16px;font-weight:650;letter-spacing:-.015em;margin:11px 0 4px}
.cap{font-size:13px;color:var(--muted);display:flex;align-items:center;gap:8px}
.cap .cut{min-width:0}
.reason{display:inline-flex;align-items:center;gap:6px;margin-top:9px;font-size:13px;color:#ff8291;text-align:left}
.reason:hover{text-decoration:underline}
.reason svg{width:14px}
.page{padding:42px var(--pad) 32px}
.page .sectionHead{margin-top:36px}
.page>p,.sub{margin-top:9px;color:var(--muted);line-height:1.6}
.filters{margin:24px 0;gap:10px;flex-wrap:wrap}
.pill,.chip,select,.field{background:#191a21;border-radius:30px;padding:9px 17px;border:1px solid var(--line);color:#dcdee6;font-size:14px}
.field,select{border-radius:10px;min-height:42px}
.field{min-width:0}
select{cursor:pointer}
.active.pill,.active.chip{background:#ff354c20;border-color:#fa334c95;color:#ff7b8a}
.empty{padding:65px 15px;text-align:center}
.empty p{margin:10px auto 22px;color:var(--muted);max-width:480px}
.empty .btn,.more{margin:28px auto 0}
.userBox{border:1px solid var(--line);background:linear-gradient(105deg,#22171f,#14151b 60%);border-radius:18px;padding:22px 25px;flex-wrap:wrap;margin:25px 0}
.userBox .avatar{height:48px;width:48px}
.userBox .link{color:#f0d0d5}
.userBox h3{margin-bottom:3px}
.info{display:flex;align-items:center;gap:8px;line-height:1.45;color:#c6c6d1;font-size:14px}
.info svg{width:17px;height:17px}
dialog{color:#fff;background:#14151b;padding:0;border-radius:21px;border:1px solid #ffffff20;width:min(900px,93vw);max-width:none;max-height:91dvh;box-shadow:0 25px 120px #000b;scrollbar-width:thin;scrollbar-color:#4b4c53 transparent}
dialog::backdrop{background:#030409c9;backdrop-filter:blur(8px)}
dialog{overflow:hidden}
dialog.picker{width:min(480px,94vw)}
.close{position:absolute;right:16px;top:16px;background:#252631;z-index:2}
.pad{padding:30px;overflow:auto;max-height:inherit;overscroll-behavior:contain;scrollbar-width:thin;scrollbar-color:#4b4c53 transparent}
.details{display:grid;grid-template-columns:205px 1fr;gap:28px}
.detailImg{height:auto;aspect-ratio:2/3;border-radius:13px}
.details h2,.picker h2{padding-right:40px;margin:4px 0 13px}
.details h2{font-size:30px}
.details .meta{gap:9px}
.overview{line-height:1.65;color:#c9cad4;font-size:15px;margin:16px 0;max-height:170px;overflow-y:auto}
.details .btn,.userBox .btn{min-height:40px;font-size:14px;padding:0 15px}
.rater{margin-top:16px}
.stars{display:inline-flex;gap:4px}
.stars>span{position:relative}
.stars svg{height:25px;width:25px;fill:#43454e;stroke:none;display:block}
.stars .fill{position:absolute;inset:0;overflow:hidden}
.stars .fill svg{fill:var(--gold)}
.stars button{position:absolute;top:0;bottom:0;width:50%;left:0}
.stars button+button{left:50%}
.ratingText{color:var(--gold);font-weight:700}
.small{font-size:13px}
.similar{margin-top:28px;--cols:5}
.similar .sectionHead{margin:0 0 14px}
.similar .poster{border-radius:9px}
.similar .name{font-size:14px}
.similar .save{display:none}
.similar .railBtn{opacity:1}
.why{background:#ffffff05;border-radius:14px;border:1px solid var(--line);padding:19px;margin-top:24px}
.why h3{font-size:18px;display:flex;align-items:center;gap:9px}
.why h3 svg{color:var(--accent)}
.why p{color:#c4c5cf;margin:10px 0;font-size:14px}
.tableWrap{overflow:auto;max-height:280px}
table{border-collapse:collapse;font-size:13px;text-align:right;width:100%;white-space:nowrap}
th,td{padding:10px;border-bottom:1px solid var(--line)}
th{font-size:12px;color:var(--muted);font-weight:500}
th:first-child,td:first-child{text-align:left;padding-left:0;white-space:normal;min-width:130px}
td:last-child{font-weight:650}
.sum{margin-top:14px;justify-content:flex-end}
#people{max-height:40vh;overflow:auto;margin-top:12px}
#userQuery{width:100%}
.mini{display:flex;align-items:center;text-align:left;gap:12px;border-radius:10px;width:100%;padding:9px;color:#fff}
.mini:hover,.mini:focus-visible{background:#ffffff0e}
.mini img{width:36px;height:52px;border-radius:5px}
.mini small{display:block;margin-top:3px}
.mini .cut{max-width:255px}
.mini .check{margin-left:auto;color:#ff5165}
#toast{background:#282933;color:white;border:1px solid #ffffff21;position:fixed;left:50%;bottom:26px;transform:translateX(-50%);font-size:14px;padding:13px 20px;border-radius:12px;box-shadow:0 5px 16px #0005;z-index:10;width:max-content;max-width:90vw}
footer{margin:38px var(--pad) 0;padding:24px 0 32px;border-top:1px solid var(--line);font-size:13px;color:var(--muted)}
@media(min-width:1650px){:root{--cols:7}}
@media(max-width:1180px){:root{--cols:5;--pad:4%}.nav{gap:20px}.bar{gap:26px}.search{width:185px}.heroCopy p{max-width:47%}}
@media(max-width:1010px){#account b,#account>svg,.search kbd{display:none}.bar{gap:22px}.nav{gap:15px;font-size:14px}.tools{gap:13px}.logo{font-size:22px}.search{width:155px}.art{background-position:65% var(--slide)}}
@media(max-width:850px){
:root{--cols:4;--head:66px}.bar{height:auto;flex-wrap:wrap;gap:0;padding-top:13px}
.nav{order:3;width:100%;height:46px;gap:28px}.search{width:33vw}.heroCopy p{max-width:51%}
#account b,#account>svg{display:inline-block}
.hero{min-height:380px}.heroCopy{padding-top:33px;padding-bottom:48px}.hero h1{font-size:48px}
.controls{gap:9px;bottom:11%}.controls .round{width:34px;height:34px}
.details{grid-template-columns:155px 1fr;gap:18px}.similar{--cols:4}.pad{padding:24px}
}
@media(max-width:640px){
#account b,#account>svg{display:none}
:root{--cols:3;--gap:13px;--pad:5%}
.hero{min-height:472px;align-items:flex-end}.art{bottom:auto;height:60%;background-position:69% var(--slide)}
.hero:after{background:linear-gradient(0deg,var(--bg) 40%,#0a0b0ff0 42%,#0a0b0f40 74%,transparent 100%)}
.heroCopy{padding-bottom:52px;padding-top:164px}.heroCopy p{max-width:100%;font-size:14px;margin:12px 0 19px}
.hero h1,.hero h1.long{font-size:clamp(33px,10vw,50px);margin:8px 0 12px}
.hero .btn{height:43px;min-height:0;padding:0 17px;font-size:14px}
.eyebrow{font-size:10px}.controls{bottom:7px;left:var(--pad);justify-content:center}.controls .round{border:none;background:none}
.meta{font-size:13px;gap:9px}.rating small{font-size:12px}.logo{font-size:21px;gap:6px}.logo svg{width:29px;height:30px}
.nav{justify-content:space-between;font-size:13px;gap:6px}
.search{width:37vw;height:35px;padding:0 10px;gap:6px}.search input{font-size:13px}.tools{gap:8px}.avatar,.avatar svg{width:32px;height:32px}
#searchList{position:fixed;right:4vw;top:56px;min-width:0;width:92vw}
.name{font-size:14px;margin-top:7px}.cap{font-size:12px}.cap i{width:3px;height:3px}
.sectionHead{margin-bottom:12px;gap:6px}.sectionHead h2{font-size:20px;gap:8px}.sectionHead h2 svg{width:21px}
.link{font-size:13px}.rail{grid-auto-columns:38%}.railWrap{margin-right:calc(-1 * var(--pad))}.railBtn{display:none}
.shelf{padding-bottom:6px}.grid{gap:21px var(--gap)}.poster{border-radius:9px}
.page{padding-top:27px}.page .sectionHead{margin-top:25px}
.page .grid{--cols:2}.userBox{padding:18px}.userBox .avatar{display:none}.userBox .actions{flex-wrap:wrap}
.userBox .btn{font-size:13px;padding:0 10px}.filters{gap:7px}.pill,.field,select{font-size:13px;padding:9px 12px}
.filters .field{width:100%;order:3}dialog{max-height:93dvh;width:96vw}.pad{padding:19px}.close{width:34px;height:34px;right:10px;top:10px}
.details{grid-template-columns:92px 1fr;gap:14px}.details>div{display:contents}.detailImg{grid-row:1/3}.details h2{font-size:22px;align-self:end;margin:0}.details .meta{align-self:start;gap:7px}
.details .overview,.details .actions,.rater{grid-column:1/-1;margin:0}.rater{padding-top:3px}
.why{padding:13px;margin-top:18px}.similar .railWrap{margin:0}.why h3{font-size:16px}.similar .rail{grid-auto-columns:37%}
}
@media(max-width:370px){.logo{font-size:18px}.search{width:34vw}.search input{font-size:12px}.sectionHead h2{font-size:18px}.nav{font-size:12px}.hero .btn{padding:0 12px}}
@media(prefers-reduced-motion:reduce){*{transition:none!important;scroll-behavior:auto!important}}
</style>
</head>
<body>
<header class="top">
  <div class="bar">
    <a href="#home" class="logo" aria-label="CineMatch · Trang chủ">
      <svg viewBox="0 0 42 42" aria-hidden="true">
        <path fill="#fa334c" d="M4 9Q4 3 10 3h6L8 16H4zm15-6h8l-8 13h-8zm11 0h3q5 0 6 5l-5 8H22zM4 18h35v14q0 7-7 7H11q-7 0-7-7Z"/>
        <path d="M17 22.5v12l11-6z" fill="white"/>
      </svg>CineMatch
    </a>
    <nav class="nav" aria-label="Điều hướng">
      <a href="#home">Trang chủ</a><a href="#picks">Gợi ý cho bạn</a>
      <a href="#explore">Khám phá</a><a href="#library">Thư viện</a>
    </nav>
    <div class="tools">
      <div class="search">
        <span data-icon="search"></span>
        <input id="q" type="search" placeholder="Tìm kiếm phim..." aria-label="Tìm kiếm phim" autocomplete="off">
        <kbd>/</kbd><div id="searchList" hidden></div>
      </div>
      <button class="row" id="account" data-action="users" title="Đổi người dùng" aria-label="Đổi người dùng"></button>
    </div>
  </div>
</header>
<main id="main"><p class="page muted">Đang tải danh mục phim…</p></main>
<footer class="row between wrap"><span>CineMatch &nbsp;·&nbsp; MovieLens & TMDB</span>
<button class="link" data-action="about">Cách gợi ý phim <span data-icon="info"></span></button></footer>
<dialog id="modal" aria-labelledby="modalTitle"></dialog>
<div id="toast" role="status" hidden></div>
<script>
const icons = {
 search:'<circle cx="10.7" cy="10.7" r="7.4"/><path d="m16 16 5 5"/>',
 down:'<path d="m6 9 6 6 6-6"/>', left:'<path d="m15 6-6 6 6 6"/>', right:'<path d="m9 6 6 6-6 6"/>',
 close:'<path d="m6 6 12 12M6 18 18 6"/>', plus:'<path d="M12 5v14M5 12h14"/>',
 info:'<circle cx="12" cy="12" r="9"/><path d="M12 11v5m0-9v.7"/>',
 bookmark:'<path d="M6 4.8A1.8 1.8 0 0 1 7.8 3h8.4A1.8 1.8 0 0 1 18 4.8V21l-6-4-6 4z"/>',
 star:'<path d="m12 2 3.03 6.42 6.97.9-5.1 4.9 1.37 7.1-6.27-3.5-6.27 3.5 1.37-7.1L2 9.32l6.97-.9z"/>',
 spark:'<path fill="currentColor" stroke="none" d="M9 4Q10 12 18 13Q10 14 9 22Q8 14 0 13Q8 12 9 4M18 0Q18.8 5 24 6Q18.8 7 18 12Q17 7 12 6Q17 5 18 0M19 16Q19.6 19 23 20Q19.6 20.4 19 24Q18.3 20.4 15 20Q18.3 19 19 16"/>',
 fire:'<path fill="currentColor" stroke="none" d="M12 1c1 7-9 9-9 15a9 9 0 0 0 18-1c0-4-2-6-3-7 .6 4-2.4 5-2.4 5S18 5 12 1m0 12s4 4 3.1 6a3.5 3.5 0 0 1-6.4 0c-.8-2.6 2.4-3.5 3.3-6"/>',
 history:'<path d="M3 11a9 9 0 1 1 2 7M3 5v6h6m3-4v6l3 2"/>',
 check:'<path d="m4 12 5 5L20 6"/>', user:'<circle cx="12" cy="8" r="4"/><path d="M4 21v-2a6 6 0 0 1 6-6h4a6 6 0 0 1 6 6v2"/>'
};
const $ = (selector,root=document)=>root.querySelector(selector);
const $$ = (selector,root=document)=>[...root.querySelectorAll(selector)];
const icon = name => `<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">${icons[name]}</svg>`;
const esc = value=>String(value).replaceAll('&','&amp;').replaceAll('<','&lt;').replaceAll('>','&gt;').replaceAll('"','&quot;');
const normal = s=>s.normalize("NFD").replace(/[\u0300-\u036f]/g,"").replace(/[đĐ]/g,'d').toLowerCase().replace(/[^a-z0-9]+/g,' ').trim();
const main=$('#main'), modal=$('#modal'), query=$('#q'), list=$('#searchList');
const poster = m=>`<img src="/posters/${m.id}" alt="${esc(m.title)}" loading="lazy">`;
const userName = uid=>uid?'User '+uid:'Hồ sơ mới';
const avatar = uid=>`<span class="avatar"><svg viewBox="0 0 40 40" aria-hidden="true">
<circle cx="14" cy="17" r="2.1" fill="white"/><circle cx="26" cy="17" r="2.1" fill="white"/>
<path d="M13 24q7 7 14 0" fill="none" stroke="white" stroke-width="2.1" stroke-linecap="round"/></svg></span>`;
const fmt = n=>Number(n).toLocaleString('vi-VN');
const stars = n=>`<span class="rating">${icon('star')}${n.toFixed(1)}</span>`;
function read(storage,key,fallback){
    try{return JSON.parse(storage.getItem('cine:'+key))??fallback}catch{return fallback}
}
function write(storage,key,value){
    try{storage.setItem('cine:'+key,JSON.stringify(value))}catch{notify('Trình duyệt đang chặn lưu dữ liệu.')}
}
let catalog, movies, popular, profile, scores, historyMap, user, edits, bookmarks;
let slide=0, selected=null, limit=24, libraryTab='saved', filter='', genre='', sort='pop', toastTimer, busy=false;
function route(){
    const page=location.hash.slice(1).split('?')[0];
    return ['explore','library','picks'].includes(page)?page:'home';
}
const recIds=()=>profile.recommendations.map(r=>r.id);
const likedIds=()=>profile.history.filter(([,v])=>v>=4).map(([id])=>id);
const savedIds=()=>[...bookmarks].reverse();
const sourceName=()=>profile.liked?'KNN':'Phổ biến';

async function api(path, data){
    const res=await fetch('/api/'+path, data?{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(data)}:{});
    if(!res.ok) throw Error('Không tải được dữ liệu. Hãy kiểm tra lại ứng dụng Python.');
    return res.json();
}
function notify(message){
    const el=$('#toast');
    clearTimeout(toastTimer);
    el.textContent=message;
    el.hidden=false;
    toastTimer=setTimeout(()=>el.hidden=true,2500);
}
async function setProfile(uid,ratings=read(sessionStorage,'ratings'+uid,{})){
    if(busy)return false;
    busy=true;
    try{
        const data=await api('profile',{user:uid,ratings});
        profile=data;user=uid;edits=ratings;
        historyMap=new Map(profile.history);
        scores=new Map(profile.recommendations.map(r=>[r.id,r]));
        bookmarks=new Set(read(localStorage,'list'+uid,[]).filter(id=>movies.has(id)));
        write(sessionStorage,'user',uid);
        write(sessionStorage,'ratings'+uid,ratings);
        $('#account').innerHTML=avatar(uid)+`<b>${userName(uid)}</b>`+icon('down');
        return true;
    } finally {busy=false}
}

function meta(m){
    const tags=m.genres.filter(g=>g!=='IMAX').slice(0,3);
    return `<div class="meta"><span class="row" style="gap:5px">${stars(m.avg)}<small>/5</small></span>
        <i></i>${m.year}<i></i>${tags.join(' · ')}${m.genres.includes('IMAX')?'<span class="tag">IMAX</span>':''}</div>`;
}
function saveButton(id,small=false){
    const saved=bookmarks.has(id);
    const label=saved?'Bỏ lưu phim':'Lưu phim';
    return `<button class="${small?'save':'btn glass'}${saved?' saved':''}" data-action="save" data-id="${id}"
      title="${label}" aria-label="${label}" aria-pressed="${saved}">${icon('bookmark')}${small?'':saved?'Đã lưu':label}</button>`;
}
function hero(){
    const item=catalog.features[slide], m=movies.get(item.id);
    return `<section class="hero" aria-label="Phim nổi bật">
        <div class="art" style="--slide:${[0,49.7,100][slide]}%"></div>
        <div class="heroCopy">
           <div class="eyebrow">Phim nổi bật</div>
           <h1 class="${m.title.length>12?'long':''}">${esc(m.title)}</h1>
           ${meta(m)}
           <p>${esc(item.text)}</p>
           <div class="actions">
             <button class="btn primary" data-action="open" data-id="${m.id}">${icon('info')} Xem chi tiết</button>
             ${saveButton(m.id)}
           </div>
        </div>
        <div class="row controls">
          <button class="round" data-action="prev" aria-label="Phim trước">${icon('left')}</button>
          <div class="row dots">${catalog.features.map((f,i)=>`<button data-action="slide" data-id="${i}" class="dot ${i===slide?'current':''}" aria-label="${esc(movies.get(f.id).title)}"></button>`).join('')}</div>
          <button class="round" data-action="next" aria-label="Phim tiếp theo">${icon('right')}</button>
        </div>
    </section>`;
}
function card(id,mode='',rank=0,sim=0){
    const m=movies.get(id), rec=scores.get(id);
    let badge=stars(m.avg), caption=m.genres[0],why='';
    if(mode==='history')badge=`${icon('star')} Bạn chấm ${historyMap.get(id)}`;
    if(mode==='similar')badge=`${(sim*100).toFixed(1)}% tương đồng`;
    if(mode==='ranked'){
        badge=`#${rank} &nbsp;·&nbsp; ${profile.liked?rec.score.toFixed(4)+' điểm':rec.score+' lượt thích'}`;
        why=`<button class="reason" data-action="why" data-id="${id}">${icon('info')} Vì sao được gợi ý?</button>`;
    }
    return `<article class="card">
        <button class="cardOpen" data-action="open" data-id="${id}" title="${esc(m.title)}">
          <span class="poster">${poster(m)}<span class="badge">${badge}</span></span>
          <span class="name">${esc(m.title)}</span><span class="cap">${m.year}<i></i><span class="cut">${esc(caption||'')}</span></span>
        </button>${saveButton(id,true)}${why}
    </article>`;
}
function rail(ids,mode='',similar=[]){
    return `<div class="railWrap">
        <div class="rail">${ids.map((id,i)=>card(id,mode,i+1,similar[i]?.sim)).join('')}</div>
        <button class="round railBtn prev" data-action="rail" data-id="-1" aria-label="Cuộn trái" hidden>${icon('left')}</button>
        <button class="round railBtn next" data-action="rail" data-id="1" aria-label="Cuộn phải">${icon('right')}</button>
    </div>`;
}
function setupRails(root){
    for(const el of $$('.rail',root)){
        const sync=()=>{
            $('.prev',el.parentElement).hidden=el.scrollLeft<3;
            $('.next',el.parentElement).hidden=el.scrollLeft+el.clientWidth>=el.scrollWidth-3;
        };
        el.onscroll=sync;sync();
    }
}
function shelf(title,symbol,href,ids,mode=''){
    if(!ids.length)return '';
    return `<section class="shelf"><div class="row between sectionHead">
       <h2>${icon(symbol)}${title}</h2><a class="link" href="#${href}">Xem tất cả ${icon('right')}</a></div>
       ${rail(ids,mode)}</section>`;
}
function home(){
    const picks=profile.liked?shelf('Gợi ý cho bạn','spark','picks',recIds()):'';
    return (catalog.features.length?hero():'')+picks+
        shelf('Phim phổ biến','fire','explore',popular.slice(0,18))+
        (!profile.liked?empty('Khám phá phim theo sở thích','Chấm một bộ phim từ 4 sao để nhận gợi ý riêng.','Khám phá phim','explore'):'')+
        shelf('Phim đã lưu','bookmark','library?saved',savedIds().slice(0,18))+
        shelf('Phim bạn yêu thích','history','library?liked',likedIds().slice(0,18),'history');
}
function empty(title,text,btn,link){
    return `<div class="empty"><h3>${title}</h3><p>${text}</p><button class="btn primary" data-action="go" data-link="${link}">${btn}</button></div>`;
}
function userBox(){
    const changed=Object.keys(edits).length;
    return `<section class="row between userBox">
      <div class="row">${avatar(user)}<div><h3>${userName(user)}</h3>
      <span class="muted">${fmt(profile.history.length)} phim đã đánh giá · ${fmt(profile.liked)} phim yêu thích</span></div></div>
      <div class="actions">${changed?'<button class="link" data-action="reset">Hoàn tác đánh giá thử</button>':''}
      <button class="btn" data-action="users">${icon('user')} Đổi hồ sơ</button>
      ${route()==='library'?'<a class="btn primary" href="#picks">'+icon('spark')+' Gợi ý phim</a>':
        '<a class="btn" href="#library?history">'+icon('history')+' Lịch sử</a>'}</div></section>`;
}
function picks(){
    const info=profile.liked?`Xếp hạng bằng ${catalog.k} láng giềng cho mỗi phim bạn chấm từ 4 sao. Chọn một phim để xem cách tính điểm.`:
        'Bạn chưa chấm phim nào từ 4 sao. Danh sách tạm xếp theo độ phổ biến.';
    return `<section class="page"><h1>Gợi ý cho bạn</h1>${userBox()}
        <div class="row between sectionHead"><h2>${icon('spark')}Top ${scores.size} · ${sourceName()}</h2>
        <button class="link" data-action="about">Cách tính ${icon('info')}</button></div>
        <p class="sub">${info}</p>
        ${!profile.liked?'<a class="btn primary" href="#explore" style="width:fit-content;margin-top:15px">Chọn phim để đánh giá</a>':''}
        <div class="grid" style="margin-top:24px">${recIds().map((id,i)=>card(id,'ranked',i+1)).join('')}</div>
        ${!scores.size?'<p class="sub">Bạn đã đánh giá toàn bộ phim trong danh mục.</p>':''}</section>`+
        shelf('Dựa trên phim bạn thích','history','library?liked',likedIds().slice(0,18),'history');
}
const tabs={saved:'Đã lưu',history:'Đã đánh giá',liked:'Yêu thích'};
function library(){
    const counts={saved:bookmarks.size,history:historyMap.size,liked:profile.liked};
    return `<section class="page"><h1>Thư viện</h1>${userBox()}
       <div class="row filters">${Object.entries(tabs).map(([key,label])=>`<a href="#library?${key}" class="pill ${key===libraryTab?'active':''}">${label} (${counts[key]})</a>`).join('')}</div>
       <div id="results"></div></section>`;
}
function explore(){
    const genres=[...new Set(catalog.movies.flatMap(m=>m.genres))].sort((a,b)=>a.localeCompare(b,'vi'));
    return `<section class="page">
       <h1>Khám phá phim</h1>
       <p class="sub">Chọn một phim để xem chi tiết, đánh giá và khám phá những phim tương tự.</p>
       <div class="row filters">
          <input id="filter" class="field" placeholder="Tìm trong danh mục" aria-label="Tìm trong danh mục" value="${esc(filter)}">
          <select id="genre" aria-label="Thể loại"><option value="">Tất cả thể loại</option>${genres.map(g=>`<option ${genre===g?'selected':''}>${esc(g)}</option>`).join('')}</select>
          <select id="sort" aria-label="Sắp xếp">${Object.entries({pop:'Phổ biến nhất',score:'Điểm cao nhất',year:'Năm mới nhất',name:'Tên A – Z'}).map(([key,v])=>`<option value="${key}" ${sort===key?'selected':''}>${v}</option>`).join('')}</select>
          <button class="link" data-action="clear">Xóa bộ lọc</button>
       </div>
       <div id="results"></div>
    </section>`;
}
function matches(m,q){
    return m.key.includes(q)||m.key.replaceAll(' ','').includes(q.replaceAll(' ',''));
}
function renderGrid(){
    const target=$('#results');
    if(!target)return;
    let ids,mode='',head='';
    if(route()==='explore'){
        const q=normal(filter);
        const found=catalog.movies.filter(m=>(!genre||m.genres.includes(genre))&&matches(m,q));
        const compare={pop:(a,b)=>b.pop-a.pop,year:(a,b)=>Number(b.year)-Number(a.year),
            score:(a,b)=>b.avg-a.avg||b.count-a.count,name:(a,b)=>a.title.localeCompare(b.title,'vi')};
        ids=found.sort(compare[sort]).map(m=>m.id);
        head=`<p class="muted" style="margin-bottom:16px">${fmt(ids.length)} phim</p>`;
    }else{
        ids=libraryTab==='saved'?savedIds():libraryTab==='liked'?likedIds():[...historyMap.keys()];
        if(libraryTab!=='saved')mode='history';
    }
    if(!ids.length){
        target.innerHTML=route()==='explore'?empty('Không tìm thấy phim','Thử tên khác hoặc bỏ bớt bộ lọc.','Xóa bộ lọc','clear'):
            empty('Chưa có phim trong mục này',({saved:'Nhấn biểu tượng lưu trên poster để thêm phim.',history:'Chọn một phim và chấm điểm từ 0,5 đến 5 sao.',liked:'Phim được chấm từ 4 sao sẽ xuất hiện ở đây.'})[libraryTab],'Khám phá phim','explore');
        return;
    }
    target.innerHTML=head+`<div class="grid">${ids.slice(0,limit).map(id=>card(id,mode)).join('')}</div>`+
        (ids.length>limit?`<button class="btn more" data-action="more">Xem thêm ${icon('down')}</button>`:'');
}
function render(){
    if(!profile)return;
    const page=route();
    for(const a of $$('.nav a'))a.classList.toggle('active',a.hash==='#'+page);
    main.innerHTML=({home,picks,library,explore}[page]||home)();
    renderGrid();
    setupRails(main);
}
function navigate(){
    closeDialog();
    list.hidden=true;query.value='';
    limit=24;filter='';sort='pop';genre='';
    const arg=location.hash.split('?')[1]||'';
    if(route()==='library')libraryTab=Object.hasOwn(tabs,arg)?arg:'saved';
    if(route()==='explore')filter=new URLSearchParams(arg).get('q')||'';
    render();
    window.scrollTo(0,0);
}

function closeDialog(){
    selected=null;
    if(modal.open)modal.close();
}
function showDialog(content,compact=false){
    modal.className=compact?'picker':'';
    modal.innerHTML=`<button class="round close" data-action="close" aria-label="Đóng">${icon('close')}</button><div class="pad">${content}</div>`;
    if(!modal.open)modal.showModal();
    $('.pad',modal).scrollTop=0;setupRails(modal);
}
function about(){
    selected=null;
    showDialog(`<h2 id="modalTitle">Cách gợi ý phim</h2>
    <p class="overview">Mô hình ${esc(catalog.name)} tìm ${catalog.k} phim gần nhất với mỗi phim bạn thích theo khoảng cách Euclidean.</p>
    <div class="row wrap">${['Thể loại','Mô tả','Poster'].map((name,i)=>`<span class="chip">${name} ${catalog.weights[i]}%</span>`).join('')}</div>
    <p class="overview">Mỗi phim bạn chấm từ 4 sao góp điểm cho các phim lân cận theo công thức (số sao − 3) / (1 + khoảng cách). Hệ thống cộng điểm, loại phim đã đánh giá và lấy 10 phim đứng đầu.</p>
    <p class="sub">Khi bằng điểm, hệ thống ưu tiên phim có nhiều lượt thích trong tập train. Nếu bạn chưa có phim yêu thích, hệ thống xếp hạng theo số lượt thích này.</p>
    <p class="sub">Ngôi sao vàng trên poster là điểm trung bình từ các đánh giá MovieLens trong danh mục. Điểm KNN là tổng điểm gợi ý, có thể vượt 5.</p>`,true);
}
function users(){
    selected=null;
    showDialog(`<h2 id="modalTitle">Chọn hồ sơ</h2>
        <p class="sub">${catalog.users.length} hồ sơ MovieLens. Đánh giá thử chỉ áp dụng trong phiên hiện tại.</p>
        <button class="mini" style="margin:14px 0;border:1px dashed #ffffff35" data-action="choose" data-id="0">
            <span class="round">${icon('plus')}</span><span>Hồ sơ mới<small>Chọn phim và tự chấm điểm</small></span>
        </button>
        <input class="field" id="userQuery" placeholder="Nhập mã người dùng, ví dụ 388" inputmode="numeric" aria-label="Mã người dùng">
        <div id="people"></div>`,true);
    const input=$('#userQuery');
    function update(){
        const q=input.value.trim().replace(/^user\s*/i,'');
        const ids=catalog.users.filter(id=>String(id).startsWith(q));
        if(!q&&user)ids.unshift(...ids.splice(ids.indexOf(user),1));
        $('#people').innerHTML=ids.map(id=>`<button class="mini" data-action="choose" data-id="${id}">
        ${avatar(id)}${userName(id)}${id===user?'<span class="check">'+icon('check')+'</span>':''}</button>`).join('')||'<p class="sub">Không tìm thấy mã người dùng này.</p>';
        $('#people').scrollTop=0;
    }
    input.oninput=update;input.onkeydown=e=>{if(e.key==='Enter')$('#people button')?.click()};
    update();input.focus();
}
function explanation(id){
    const rec=scores.get(id);
    if(!rec)return '';
    const rank=recIds().indexOf(id)+1;
    let detail='';
    if(!profile.liked){
        detail=`<p>Hồ sơ chưa có phim được chấm từ 4 sao. Phim này có <b>${rec.score} lượt thích</b> trên tập train.</p>`;
    }else if(!rec.reasons.length){
        detail='<p>Không còn đủ phim có điểm KNN dương. Phim này được chọn theo độ phổ biến trong các phim cùng 0 điểm.</p>';
    }else{
        detail=`<p>${rec.reasons.length} phim yêu thích góp điểm. Mỗi phim đóng góp (số sao − 3) × độ tương đồng.</p>
         <div class="tableWrap"><table><thead><tr><th>Phim yêu thích</th><th>Sao</th><th>Trọng số</th><th>Hạng / ${catalog.k}</th><th>Khoảng cách</th><th>Tương đồng</th><th>Đóng góp</th></tr></thead>
         <tbody>${rec.reasons.map(r=>`<tr>
            <td>${esc(movies.get(r.id).title)}</td><td>${r.stars}</td><td>${r.stars-3}</td><td>${r.rank}</td>
            <td>${r.distance.toFixed(4)}</td><td>${r.sim.toFixed(4)}</td><td>${r.vote.toFixed(4)}</td></tr>`).join('')}</tbody></table></div>
         <div class="row sum">Tổng điểm KNN <strong>${rec.score.toFixed(5)}</strong></div>`;
    }
    return `<section class="why"><h3>${icon('spark')} Vì sao phim đứng hạng ${rank}?</h3>${detail}</section>`;
}
function makeStars(rating){
    return [1,2,3,4,5].map(i=>`<span>${icon('star')}<span class="fill" style="width:${Math.max(0,Math.min(1,rating-i+1))*100}%">${icon('star')}</span>
     ${[i-.5,i].map(v=>`<button aria-label="Chấm ${v} sao" aria-pressed="${v===rating}" title="${v} sao" data-action="rate" data-id="${v}"></button>`).join('')}</span>`).join('');
}
function paintStars(n){
    $$('.stars .fill').forEach((el,i)=>el.style.width=Math.min(100,Math.max(0,(n-i)*100))+'%');
    $('#points').textContent=n?fmt(n)+'/5':'Chưa chấm';
}
function rateBox(id){
    const n=historyMap.get(id)||0;
    return `<div class="rater">
        <div class="row wrap"><b>Đánh giá của bạn</b><span class="stars">${makeStars(n)}</span>
        <span class="ratingText small" id="points">${n?fmt(n)+'/5':'Chưa chấm'}</span></div>
        <div class="row wrap small muted" style="margin-top:6px">
        ${edits[id]?'<button class="link" data-action="undo">Hoàn tác</button>':'Chọn nửa trái hoặc phải của sao để chấm từng 0,5 điểm.'}
        </div></div>`;
}
const movieData=new Map();
async function showFilm(id,why=false){
    list.hidden=true;
    selected=id;
    const m=movies.get(id);
    if(!movieData.has(id))movieData.set(id,await api('movie/'+id));
    if(selected!==id)return;
    const detail=movieData.get(id);
    showDialog(`<div class="details">
       <img class="detailImg" src="/posters/${m.id}" alt="${esc(m.title)}">
       <div><h2 id="modalTitle">${esc(m.title)}</h2>
         ${meta(m)}<p class="muted small" style="grid-column:1/-1;margin-top:5px">${fmt(m.count)} lượt đánh giá</p>
         <p class="overview">${esc(detail.overview||'Chưa có mô tả phim.')}</p>
         <div class="actions wrap">${saveButton(id)}<button class="btn primary" data-action="go" data-link="picks">${icon('spark')} Gợi ý phim</button></div>
         ${rateBox(id)}
       </div></div>
       ${explanation(id)}
       <div class="similar"><div class="row between sectionHead"><h3>Phim tương tự</h3><small>${detail.similar.length} láng giềng</small></div>
       ${rail(detail.similar.map(s=>s.id),'similar',detail.similar)}</div>`);
    const bar=$('.stars');
    bar.onpointerover=e=>{const btn=e.target.closest('button');if(btn)paintStars(+btn.dataset.id)};
    bar.onpointerleave=()=>paintStars(historyMap.get(id)||0);
    if(why)$('.why',modal)?.scrollIntoView({block:'nearest'});
}
async function rate(n){
    const id=selected,next={...edits};
    if(n)next[id]=n;else delete next[id];
    if(!await setProfile(user,next))return;
    render();
    if(selected===id){
        await showFilm(id);
        $('.rater .muted').insertAdjacentHTML('beforeend','<span>Đã cập nhật gợi ý trong phiên này.</span>');
    }
}
function toggleSave(id){
    if(bookmarks.has(id))bookmarks.delete(id);else bookmarks.add(id);
    write(localStorage,'list'+user,[...bookmarks]);
    for(const b of $$(`[data-action="save"][data-id="${id}"]`))b.outerHTML=saveButton(id,b.classList.contains('save'));
    if(route()==='library'||route()==='home'){
        const positions=$$('.rail',main).map(el=>el.scrollLeft);
        render();
        $$('.rail',main).forEach((el,i)=>el.scrollLeft=positions[i]||0);
    }
    if(!modal.open)notify(bookmarks.has(id)?'Đã thêm vào thư viện':'Đã bỏ lưu phim');
}
function search(){
    const q=normal(query.value);
    if(!q||!catalog){list.hidden=true;return}
    const hits=catalog.movies.filter(m=>matches(m,q)).sort((a,b)=>Number(b.key.startsWith(q))-Number(a.key.startsWith(q))||b.pop-a.pop);
    list.innerHTML=hits.slice(0,5).map(m=>`<button class="mini" data-action="open" data-id="${m.id}">
      ${poster(m)}<span class="cut">${esc(m.title)}<small>${m.year} · ${esc(m.genres[0]||'')}</small></span></button>`).join('')+
      (hits.length?`<button class="link" data-action="matches">Xem tất cả ${hits.length} kết quả ${icon('right')}</button>`:'<p style="padding:14px">Không có phim phù hợp.</p>');
    list.hidden=false;
}
function allResults(){
    if(!query.value.trim())return;
    const hash='#explore?q='+encodeURIComponent(query.value.trim());
    if(location.hash===hash)navigate();else location.hash=hash;
    query.blur();list.hidden=true;
}
function changeSlide(n){
    slide=(n+catalog.features.length)%catalog.features.length;
    $('.hero').outerHTML=hero();
}
function clearFilters(){
    if(location.hash==='#explore')navigate();else location.hash='explore';
}
async function handleClick(e){
    if(!e.target.closest('.search'))list.hidden=true;
    if(e.target===modal){
        const r=modal.getBoundingClientRect();
        if(e.clientX<r.left||e.clientX>r.right||e.clientY<r.top||e.clientY>r.bottom)closeDialog();
    }
    const el=e.target.closest('[data-action]');
    if(!el||!profile)return;
    const action=el.dataset.action,id=Number(el.dataset.id);
    switch(action){
        case 'open':case 'why':await showFilm(id,action==='why');break;
        case 'close':closeDialog();break;
        case 'save':toggleSave(id);break;
        case 'prev':changeSlide(slide-1);break;
        case 'next':changeSlide(slide+1);break;
        case 'slide':changeSlide(id);break;
        case 'users':users();break;
        case 'choose':
            if(await setProfile(id)){
                closeDialog();
                if(!id&&!historyMap.size){location.hash='explore';render();notify('Chọn một phim để bắt đầu đánh giá.')}
                else if(route()==='picks')navigate();else location.hash='picks';
            }
            break;
        case 'about':about();break;
        case 'matches':allResults();break;
        case 'go':
            closeDialog();
            if(el.dataset.link==='clear')clearFilters();
            else if(location.hash==='#'+el.dataset.link)navigate();else location.hash=el.dataset.link;
            break;
        case 'rail':{
            const rail=$('.rail',el.parentElement);
            rail.scrollBy({left:id*rail.clientWidth,behavior:'smooth'});break;
        }
        case 'more':limit+=24;renderGrid();break;
        case 'clear':clearFilters();break;
        case 'rate':await rate(id);break;
        case 'undo':await rate(0);break;
        case 'reset':
            if(confirm('Hoàn tác tất cả đánh giá thử của hồ sơ này?')&&await setProfile(user,{})){
                render();notify('Đã hoàn tác các đánh giá thử.');
            }
            break;
    }
}
function setup(){
    for(const span of $$('[data-icon]'))span.innerHTML=icon(span.dataset.icon);
    window.addEventListener('hashchange',navigate);
    window.addEventListener('resize',()=>$$('.rail').forEach(el=>el.onscroll?.()));
    document.addEventListener('click',e=>handleClick(e).catch(err=>{
        if(modal.open)closeDialog();
        notify(err.message);
    }));
    document.addEventListener('keydown',e=>{
        if(e.key==='Escape')list.hidden=true;
        if(e.key==='/'&&!modal.open&&!e.target.matches('input,textarea,select')){
            e.preventDefault();query.focus();
        }
    });
    modal.oncancel=()=>{selected=null};
    query.oninput=search;query.onfocus=search;
    query.onkeydown=e=>{
        if(e.key==='Enter')allResults();
        if(e.key==='ArrowDown'&&!list.hidden){e.preventDefault();$('button',list)?.focus()}
    };
    main.addEventListener('input',e=>{
        if(e.target.id==='filter')filter=e.target.value;
        else if(e.target.id==='genre')genre=e.target.value;
        else if(e.target.id==='sort')sort=e.target.value;
        else return;
        limit=24;renderGrid();
    });
}
async function boot(){
    setup();
    catalog=await api('catalog');
    movies=new Map(catalog.movies.map(m=>{
        m.key=normal(m.title+' '+m.original);
        return [m.id,m];
    }));
    popular=[...catalog.movies].sort((a,b)=>b.pop-a.pop).map(m=>m.id);
    const uid=read(sessionStorage,'user',388);
    await setProfile(uid===0||catalog.users.includes(uid)?uid:catalog.users[0]);
    navigate();
}
boot().catch(err=>main.innerHTML=`<section class="page"><h2>Chưa tải được danh mục</h2><p>${esc(err.message)}</p>
  <button class="btn more" onclick="location.reload()">Thử lại</button></section>`);
</script>
</body></html>"""


if __name__ == "__main__":
    if "streamlit" in sys.modules:
        streamlit_app()
    else:
        import argparse

        parser = argparse.ArgumentParser(description="CineMatch – gợi ý phim với MovieKNN")
        parser.add_argument("--port", type=int, default=8501)
        args = parser.parse_args()
        with make_server(args.port) as app:
            print(f"CineMatch đang chạy tại http://127.0.0.1:{app.server_port}", flush=True)
            try:
                app.serve_forever()
            except KeyboardInterrupt:
                pass
