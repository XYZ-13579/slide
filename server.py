#!/usr/bin/env python3
"""Google AI モード チャットアプリ (APIキー不要)

- Playwright で Google AI モード (udm=50) を実ブラウザ操作して回答を取得
- 回答はストリーミングでブラウザUIへ中継 (Server-Sent Events)
- 会話履歴は chats.json に保存

起動:
    pip install -r requirements.txt
    playwright install chromium
    python server.py             # → http://127.0.0.1:3030 (取得用ブラウザは画面の外に配置される=既定)
    python server.py --show      # 取得用ブラウザを通常どおり画面に表示する
    python server.py --headless  # 完全に画面なし(試験的。AIモードが使えない/CAPTCHAが出やすい)
    python server.py --mock      # Googleに接続せず、ダミー回答でUIだけ確認
"""

import argparse
import html as htmllib
import ipaddress
import json
import os
import queue
import re
import socket
import threading
import time
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FutTimeout, as_completed
from datetime import datetime
from pathlib import Path
from urllib.parse import quote_plus, urljoin, urlparse

from flask import Flask, Response, jsonify, request, send_from_directory, stream_with_context

BASE_DIR = Path(__file__).resolve().parent
CHATS_FILE = BASE_DIR / "chats.json"
PROFILE_DIR = BASE_DIR / "chrome_profile"   # Cookie保存先(CAPTCHAを一度解けば楽になる)

MAX_WAIT_SEC = 900     # 回答が止まるまで待つ上限(長文でも途切れないよう十分長く)
STABLE_SEC = 4         # テキストがこの秒数変化しなければ生成完了とみなす
CAPTCHA_WAIT_SEC = 180
HIDDEN_NO_TEXT_SEC = 25   # 画面外/画面なしでこの秒数たっても何も出なければ、通常表示で自動的にやり直す
NO_TEXT_SEC = 60       # この秒数たっても回答が何も出ないときは失敗として扱う(原因調査用の画面も保存)
DEBUG_DIR = BASE_DIR / "debug"


def log(*a):
    print("[ai-mode]", *a, flush=True)


def dump_debug(page, tag="fail"):
    """失敗時に、そのとき取得ブラウザに映っていた画面とHTMLを debug/ に保存する"""
    try:
        DEBUG_DIR.mkdir(exist_ok=True)
        page.screenshot(path=str(DEBUG_DIR / f"{tag}.png"))
        (DEBUG_DIR / f"{tag}.html").write_text(page.content(), "utf-8")
        log(f"画面を保存しました: {DEBUG_DIR / (tag + '.png')}")
        return True
    except Exception as e:   # noqa: BLE001
        log("画面の保存に失敗:", e)
        return False

app = Flask(__name__)
CONFIG = {"mode": "hidden", "mock": False}   # mode: normal(画面あり) / hidden(画面外) / headless(画面なし)


# ════════════════════════════════════════════════════════
#  会話履歴の保存 (chats.json)
# ════════════════════════════════════════════════════════
_chat_lock = threading.Lock()


def _load_chats() -> list:
    try:
        return json.loads(CHATS_FILE.read_text("utf-8"))
    except (FileNotFoundError, json.JSONDecodeError):
        return []


def _save_chats(chats: list) -> None:
    tmp = CHATS_FILE.with_suffix(".tmp")
    tmp.write_text(json.dumps(chats, ensure_ascii=False, indent=1), "utf-8")
    os.replace(tmp, CHATS_FILE)   # 書き込み途中でファイルが壊れないように置換


@app.get("/api/chats")
def list_chats():
    with _chat_lock:
        return jsonify(_load_chats())


@app.put("/api/chats/<chat_id>")
def upsert_chat(chat_id):
    chat = request.get_json(force=True, silent=True) or {}
    chat["id"] = chat_id
    chat.setdefault("messages", [])
    with _chat_lock:
        chats = _load_chats()
        for i, c in enumerate(chats):
            if c.get("id") == chat_id:
                chats[i] = chat
                break
        else:
            chats.append(chat)
        _save_chats(chats)
    return jsonify(ok=True)


@app.delete("/api/chats/<chat_id>")
def delete_chat(chat_id):
    with _chat_lock:
        _save_chats([c for c in _load_chats() if c.get("id") != chat_id])
    return jsonify(ok=True)


@app.delete("/api/chats")
def delete_all_chats():
    with _chat_lock:
        _save_chats([])
    return jsonify(ok=True)


# ════════════════════════════════════════════════════════
#  Google AI モードの取得 (Playwright)
# ════════════════════════════════════════════════════════
EXTRACT_JS_TEMPLATE = r"""
() => {
  const GH = __GOOGLE_HOSTS__;
  const isG = h => GH.some(x => h === x || h.endsWith('.' + x));
  const SKIP = new Set(['script','style','button','svg','nav','form','textarea','input','img','noscript','iframe','select','video','audio','canvas','picture','template']);
  const UI = /^(すべて表示|すべてを表示|前のプロンプトにスキップ(する)?|Show all|Skip to (the )?previous prompt)$/i;
  const isUI = e => UI.test((e.textContent || '').trim()) || UI.test((e.getAttribute('aria-label') || '').trim());
  const dropped = [];
  const cache = new Map();
  const st = e => { let s = cache.get(e); if (!s) { s = getComputedStyle(e); cache.set(e, s); } return s; };
  const BLOCKD = new Set(['block','flex','grid','list-item','table','table-row','table-row-group','table-header-group','flow-root','-webkit-box']);
  const tagOf = e => e.tagName.toLowerCase();
  const isBlock = e => e.nodeType === 1 && !SKIP.has(tagOf(e)) && BLOCKD.has(st(e).display);
  const weightOf = e => { const w = st(e).fontWeight; return parseInt(w) || (w === 'bold' ? 700 : 400); };
  const italicOf = e => /^(italic|oblique)/.test(st(e).fontStyle);

  // 本文の基準の文字サイズ(文字数で重みづけした最頻値)
  const baseSize = root => {
    const h = {}, tw = document.createTreeWalker(root, NodeFilter.SHOW_TEXT);
    let n, c = 0;
    while ((n = tw.nextNode()) && c++ < 4000) {
      const t = n.textContent.trim(); if (t.length < 2) continue;
      const p = n.parentElement; if (!p || SKIP.has(tagOf(p))) continue;
      const k = Math.round(parseFloat(st(p).fontSize)) || 16;
      h[k] = (h[k] || 0) + t.length;
    }
    let best = 16, bv = 0;
    for (const k in h) if (h[k] > bv) { bv = h[k]; best = +k; }
    return best;
  };

  const run = root => {
    const base = baseSize(root);
    const links = [], idx = new Map();
    let buf = '', hold = -1, prevBottom = null;

    const reg = (a, cited) => {
      const key = a.href.split('#:~:text=')[0];
      let i = idx.get(key);
      const label = (a.getAttribute('aria-label') || '').trim();
      const parts = label ? label.split(/\s+·\s+/) : [];
      const txt = ((a.innerText || '').trim().split('\n')[0] || '').trim();
      if (i === undefined) {
        i = links.length; idx.set(key, i);
        links.push({ url: a.href, site: parts[0] || '', title: txt || parts.slice(1).join(' · '), cited: !!cited });
      } else {
        if (cited) links[i].cited = true;
        if (!links[i].site && parts[0]) links[i].site = parts[0];
        if (!links[i].title && (txt || parts.length > 1)) links[i].title = txt || parts.slice(1).join(' · ');
      }
      return i;
    };
    const ensureNL = k => {
      if (buf.length === hold) return;           // リストの印の直後では改行しない
      buf = buf.replace(/[ \t]+$/, '');
      if (!buf) return;
      const m = /\n*$/.exec(buf)[0].length;
      if (m < k) buf += '\n'.repeat(k - m);
    };
    const sub = fn => { const sb = buf, sh = hold; buf = ''; hold = -1; fn(); const r = buf; buf = sb; hold = sh; return r; };
    const wrapMark = (s, m) => {
      const mm = /^(\s*)([\s\S]*?)(\s*)$/.exec(s);
      if (!mm[2]) return s;
      return mm[1] + mm[2].split('\n').map(l => l.replace(/^(\s*)(.*?)(\s*)$/, (_, a, b, c) => b ? a + m + b + m + c : l)).join('\n') + mm[3];
    };
    const headLevel = (e, tg) => {
      const m = /^h([1-6])$/.exec(tg);
      if (m) return Math.min(+m[1], 4);
      if (e.getAttribute('role') === 'heading') return Math.min(+(e.getAttribute('aria-level') || 3), 4);
      return 0;
    };
    const kids = (n, ctx) => { for (const c of n.childNodes) walk(c, ctx); };

    // 引用チップ/リンク。処理したら true
    const anchor = (a, ctx) => {
      const href = a.href || '';
      if (!/^https?:/i.test(href)) return false;
      let host = ''; try { host = new URL(href).hostname.toLowerCase(); } catch (e) { return false; }
      if (isG(host)) return false;
      if (a.checkVisibility && !a.checkVisibility()) return true;
      const label = (a.getAttribute('aria-label') || '').trim();
      const site = label.split(/\s+·\s+/)[0];
      const txt = (a.innerText || '').trim().replace(/\s+/g, ' ');
      if (!txt || /^\+?\d+$/.test(txt) || (site && txt === site)) {   // 文字のない/サイト名だけのチップ → 引用マーカー
        buf += '\u27e6' + reg(a, true) + '\u27e7';
        return true;
      }
      const p = a.parentElement;
      const inline = !isBlock(a) && p && (p.innerText || '').trim().length > txt.length + 8;
      reg(a, false);
      if (!inline) {
        // ブロック表示や画像つきのリンク=出典カードは本文に含めない
        if (isBlock(a) || a.querySelector('img') || [...a.children].some(isBlock)) { dropped.push((a.innerText || '').trim()); return true; }
        return false;                                                 // それ以外は通常の文字として扱う
      }
      let inner = sub(() => kids(a, ctx)).replace(/\s*\n\s*/g, ' ').trim();
      if (!inner) return true;
      buf += '[' + inner.replace(/[\[\]]/g, '') + '](' + href.replace(/\)/g, '%29').replace(/ /g, '%20') + ')';
      return true;
    };

    const walk = (n, ctx) => {
      if (n.nodeType === 3) {
        let t = n.textContent.replace(/\s+/g, ' ');
        if (!buf || /\n$/.test(buf) || buf.length === hold) t = t.replace(/^ /, '');
        buf += t; return;
      }
      if (n.nodeType !== 1) return;
      const tg = tagOf(n);
      if (isUI(n)) { dropped.push((n.innerText || '').trim()); return; }
      // 数式はLaTeXのまま取り出す(画像・MathML・KaTeXなど)
      let tex = n.getAttribute('data-xpm-latex') || n.getAttribute('data-latex') || n.getAttribute('data-tex') || '';
      if (!tex && (tg === 'math' || n.matches('.katex, .katex-display, mjx-container'))) {
        const an = n.querySelector('annotation[encoding="application/x-tex"]');
        tex = an ? an.textContent : (n.getAttribute('alttext') || '');
      }
      if (!tex && tg === 'img' && /\\[a-zA-Z]+|[\^_]\{/.test(n.alt || '')) tex = n.alt;
      if (tex) {
        tex = tex.trim().replace(/^\$+|\$+$/g, '');
        const block = st(n).display === 'block' || n.getAttribute('display') === 'block' || n.matches('.katex-display');
        if (block) { ensureNL(2); buf += '$$' + tex.replace(/\s*\n\s*/g, ' ') + '$$'; ensureNL(2); }
        else buf += '$' + tex + '$';
        return;
      }
      if (tg === 'a' && anchor(n, ctx)) return;
      if (SKIP.has(tg) || n.getAttribute('aria-hidden') === 'true') return;
      if (n.checkVisibility && !n.checkVisibility()) return;
      if (tg === 'br') { buf += '\n'; return; }
      if (tg === 'hr') { ensureNL(2); buf += '---'; ensureNL(2); return; }
      if (tg === 'pre') {
        ensureNL(2); buf += '```\n' + n.innerText.trim() + '\n```'; ensureNL(2); return;
      }
      if (tg === 'table') {
        const rows = [...n.querySelectorAll('tr')].filter(r => r.closest('table') === n);
        const data = rows.map(r => [...r.children].filter(c => /^t[dh]$/.test(tagOf(c))).map(c =>
          sub(() => kids(c, { ...ctx, inList: true })).replace(/\s*\n\s*/g, ' ').replace(/\|/g, '¦').trim()
        )).filter(r => r.length);
        if (data.length) {
          ensureNL(2);
          data.forEach((cells, i) => {
            buf += '| ' + cells.join(' | ') + ' |\n';
            if (i === 0) buf += '|' + cells.map(() => ' --- |').join('') + '\n';
          });
          ensureNL(2); return;
        }
      }
      if (tg === 'ul' || tg === 'ol') {
        const ordered = tg === 'ol', depth = ctx.depth || 0;
        let k = parseInt(n.getAttribute('start') || '1') || 1;
        ensureNL(1);
        for (const li of n.children) {
          if (SKIP.has(tagOf(li)) || (li.checkVisibility && !li.checkVisibility())) continue;
          if (tagOf(li) !== 'li') { walk(li, ctx); continue; }
          ensureNL(1);
          buf += '  '.repeat(depth) + (ordered ? (k++) + '. ' : '- ');
          hold = buf.length;
          kids(li, { ...ctx, depth: depth + 1, inList: true });
          ensureNL(1);
        }
        if (!depth) ensureNL(2);
        return;
      }

      const blk = isBlock(n) && !ctx.inline;
      const s = st(n), w = weightOf(n), it = italicOf(n);
      if (!blk) {   // 文中の要素: 太字・斜体・コード
        if (tg === 'code') { const t = n.textContent.trim(); if (t) buf += '`' + t.replace(/`/g, "'") + '`'; return; }
        const bold = (w >= 600 || tg === 'b' || tg === 'strong') && !ctx.bold;
        const ital = (it || tg === 'i' || tg === 'em') && !ctx.ital;
        let inner = sub(() => kids(n, { ...ctx, bold: ctx.bold || bold, ital: ctx.ital || ital }));
        if (bold) inner = wrapMark(inner, '**');
        if (ital) inner = wrapMark(inner, '*');
        buf += inner; return;
      }

      const hasBlockKid = [...n.children].some(c => isBlock(c) || /^(ul|ol|table|pre|hr)$/.test(tagOf(c)));
      const rowFlex = /flex/.test(s.display) && /^row/.test(s.flexDirection);
      if (hasBlockKid && !rowFlex) { ensureNL(1); kids(n, ctx); ensureNL(1); return; }

      // 1つの段落/行にあたる要素
      const r = n.getBoundingClientRect();
      const fs = parseFloat(s.fontSize) || base, ratio = fs / base;
      const plainLen = (n.innerText || '').trim().length;
      let hl = headLevel(n, tg);
      if (!hl && !ctx.inList && plainLen > 0 && plainLen <= 120 && ratio >= 1.18 && w >= 500) hl = ratio >= 1.5 ? 1 : ratio >= 1.32 ? 2 : 3;
      const small = !hl && !ctx.inList && ratio > 0 && ratio <= 0.87;
      const bold = !hl && w >= 600 && !ctx.bold, ital = !hl && it && !ctx.ital;
      const c2 = { ...ctx, inline: true, bold: ctx.bold || bold || !!hl, ital: ctx.ital || ital || !!hl };
      let text = sub(() => kids(n, c2)).trim();
      if (!text) return;
      if (hl) {
        ensureNL(2); buf += '#'.repeat(hl) + ' ' + text.replace(/\s*\n\s*/g, ' '); ensureNL(2);
      } else {
        if (bold) text = wrapMark(text, '**');
        if (ital) text = wrapMark(text, '*');
        if (small) text = '-# ' + text.replace(/\s*\n\s*/g, ' ');
        else if (tg === 'blockquote') text = text.split('\n').map(l => '> ' + l).join('\n');
        const gap = prevBottom === null ? 0 : r.top - prevBottom;
        ensureNL(!ctx.inList && (gap > 0.35 * base || gap < -2) ? 2 : 1);
        buf += text; ensureNL(1);
      }
      prevBottom = r.bottom;
    };

    walk(root, {});
    // 本文の外にあるリンク(サイト一覧など)も、出典として後ろに足す
    root.querySelectorAll('a[href^="http"]').forEach(a => {
      let host = ''; try { host = new URL(a.href).hostname.toLowerCase(); } catch (e) { return; }
      if (isG(host) || (a.checkVisibility && !a.checkVisibility())) return;
      reg(a, false);
    });
    const md = buf.replace(/[ \t]+\n/g, '\n').replace(/\n[ \t]+(?![ \t]*(?:[-*]|\d+[.)])\s)/g, '\n').replace(/\n{3,}/g, '\n\n').trim();
    // 比較用のinnerText版からも同じものを除く(こちらが採用されても混ざらないように)
    let text = root.innerText;
    for (const d of dropped) if (d) text = text.replace(d, '');
    return { text: text.trim(), md, links };
  };

  const candidates = ['div[role="main"]', '#main', '#center_col', 'main', 'body'];
  for (const sel of candidates) {
    const el = document.querySelector(sel);
    if (el && el.innerText && el.innerText.trim().length > 30) {
      try { return run(el); } catch (e) { return { text: el.innerText.trim(), md: '', links: [] }; }
    }
  }
  return { text: '', md: '', links: [] };
}
"""

# 画面上のUI文言(回答ではない行)
NOISE_LINES = {
    "AI モード", "AI Mode", "すべて", "画像", "動画", "ニュース", "ショッピング", "もっと見る",
    "ログイン", "Sign in", "All", "Images", "Videos", "News", "Shopping", "More",
    "フィードバックを送信", "Send feedback", "コピー", "Copy", "共有", "Share",
    "回答を生成しています", "Generating", "思考プロセスを表示", "Show thinking",
}
# 画面操作用の文言(行の中に混ざっていても取り除く)
UI_PHRASES = re.compile(r"前のプロンプトにスキップ(?:する)?|Skip to (?:the )?previous prompt", re.I)
UI_LINES = re.compile(r"すべて表示|すべてを表示|Show all", re.I)   # その行だけの場合に取り除く
# この行以降は回答の外(注意書き・フォローアップ入力欄など)
STOP_MARKERS = (
    "AI の回答には間違いが含まれている",
    "AI responses may include mistakes",
    "フォローアップを入力",
    "Ask anything",
    "Ask a follow-up",
)
# AIモードが使えないときに画面へ出る文言
UNAVAILABLE_MARKERS = ("AI モードをご利用いただけません", "AI Mode isn't available", "AI Mode is not available")
GOOGLE_HOSTS = ("google.com", "google.co.jp", "gstatic.com", "googleusercontent.com",
                "googleapis.com", "goo.gl")
# 引用チップの位置(⟦番号⟧)・太字・見出し・リスト・表などを保ったまま取得するスクリプト
EXTRACT_JS = EXTRACT_JS_TEMPLATE.replace("__GOOGLE_HOSTS__", json.dumps(list(GOOGLE_HOSTS)))


def clean_answer(raw: str, query: str) -> str:
    out, q = [], query.strip()
    for line in raw.splitlines():
        s = UI_PHRASES.sub("", re.sub(r"\u27e6\d+\u27e7", "", line)).strip()   # 引用マーカーも除く
        # Markdown記号(見出し・箇条書き・小さい注記・引用)と引用マーカーを除いて比較
        plain = re.sub(r"^(#{1,6}\s+|[-*]\s+|-#\s+|>\s*)", "", s).replace("**", "")
        plain = re.sub(r"\u27e6\d+\u27e7", "", plain).strip()
        if any(m in plain for m in STOP_MARKERS):
            break
        if plain in NOISE_LINES or plain == q or UI_LINES.fullmatch(plain.strip("[]* ")):
            continue
        out.append(s)
    text = "\n".join(out)
    return re.sub(r"\n{3,}", "\n\n", text).strip()


def _flat(x: str) -> str:
    """文字量の比較用: 書式記号・引用マーカー・リンクURL・番号などを取り除く"""
    x = re.sub(r"\u27e6\d+\u27e7", "", x)
    x = re.sub(r"\]\(https?://[^)\s]*\)", "", x)
    x = re.sub(r"(?m)^\s*\d+[.)]\s", "", x)
    return re.sub(r"[\s#*`>|\[\]¦-]+", "", x)


def pick_text(res: dict, query: str) -> str:
    """書式つき(Markdown)版は、元のinnerText版と中身がほぼ同じときだけ採用する(取りこぼし防止)"""
    base = clean_answer(res["text"], query)
    md = clean_answer(res.get("md") or "", query)
    return md if md and len(_flat(md)) >= 0.85 * len(_flat(base)) else base


MAX_SOURCES = 14   # 引用番号(⟦n⟧)と位置を合わせるため、順序は変えずに末尾だけ切る


def clean_links(links: list) -> list:
    res = []
    for l in links[:MAX_SOURCES]:
        url = l.get("url", "")
        if not urlparse(url).hostname:
            continue
        res.append({"url": url, "site": (l.get("site") or "").strip(),
                    "title": (l.get("title") or "").strip(), "cited": bool(l.get("cited"))})
    return res


class Job:
    def __init__(self, query: str, lang: str):
        self.query = query
        self.lang = lang
        self.out: "queue.Queue[tuple]" = queue.Queue()
        self.cancel = threading.Event()


class BrowserWorker:
    """Playwright(同期API)はスレッドに紐づくため、専用スレッド1本で全リクエストを順番に処理する"""

    def __init__(self):
        self.q: "queue.Queue[Job]" = queue.Queue()
        threading.Thread(target=self._run, daemon=True).start()

    def submit(self, job: Job) -> None:
        self.q.put(job)

    # ── ワーカースレッド ──
    def _launch(self, mode: str):
        """ブラウザ(永続プロファイル)を起動。mode: normal=画面あり / hidden=画面外 / headless=画面なし"""
        if getattr(self, "ctx", None):
            try:
                self.ctx.close()
            except Exception:   # noqa: BLE001
                pass
        headless = mode == "headless"
        args = ["--disable-blink-features=AutomationControlled",
                # 画面外/隠れたウィンドウでも描画やタイマーが止められないようにする(hiddenモードで回答が出ない対策)
                "--disable-backgrounding-occluded-windows", "--disable-renderer-backgrounding",
                "--disable-background-timer-throttling", "--disable-features=CalculateNativeWinOcclusion"]
        if mode == "hidden":
            args.append("--window-position=-32000,-32000")
        opts = dict(
            user_data_dir=str(PROFILE_DIR), headless=headless, locale="ja-JP",
            timezone_id="Asia/Tokyo", viewport={"width": 1280, "height": 900}, args=args,
        )
        try:   # channel="chromium" は新しいヘッドレス方式(通常のChromeに近く、検知されにくい)
            self.ctx = self._pw.chromium.launch_persistent_context(
                **opts, **({"channel": "chromium"} if headless else {}))
        except Exception:   # noqa: BLE001
            self.ctx = self._pw.chromium.launch_persistent_context(**opts)
        self.mode = mode

    def _run(self):
        self.ctx, self._pw, self.mode, fatal = None, None, "normal", None
        if not CONFIG["mock"]:
            try:
                from playwright.sync_api import sync_playwright
                self._pw = sync_playwright().start()
                self._launch(CONFIG["mode"])
            except Exception as e:   # noqa: BLE001
                fatal = (f"ブラウザを起動できませんでした: {e}\n"
                         "pip install playwright / playwright install chromium を実行したか確認してください。")
        while True:
            job = self.q.get()
            if job.cancel.is_set():
                continue
            try:
                if CONFIG["mock"]:
                    self._mock(job)
                elif fatal:
                    job.out.put(("error", fatal))
                else:
                    self._scrape(job)
            except Exception as e:   # noqa: BLE001
                job.out.put(("error", f"取得に失敗しました: {e}"))

    def _mock(self, job: Job):
        job.out.put(("status", "searching"))
        time.sleep(1)
        sources = [
            {"url": "https://news.yahoo.co.jp/articles/d8ee303677155e0a7ba04f9d732aaf20b2bc8fe5", "site": "Yahoo!ニュース",
             "title": "ダミー記事のタイトル(--mock用)", "cited": True,
             "description": "これは --mock モードで表示される出典カードの説明文です。実際の起動では各ページの説明文が入ります。",
             "published": "2026-10-02T09:30:00+09:00"},
            {"url": "https://x.com/troop_extra", "site": "X", "title": "troop_extra", "cited": True},
            {"url": "https://example.com/page", "site": "Example Domain", "title": "Example Domain", "cited": False,
             "description": "This domain is for use in illustrative examples in documents.", "published": "2026-06-09"},
        ]
        answer = (f"## 「{job.query}」について\n\nこれは **--mock モード** のダミー回答です。実際の起動ではここに Google AI モードの回答が表示されます。⟦0⟧⟦1⟧\n\n"
                  "### ポイント\n- 箇条書きの例その1\n- 箇条書きの例その2: `code` も表示できます⟦2⟧\n  - 入れ子の箇条書き\n- *斜体* と **太字** と [リンク](https://example.com/)\n\n"
                  "### 手順\n1. 質問を入力する\n2. 回答が少しずつ表示される\n3. 読み上げボタンで音声再生\n\n"
                  "| 項目 | 内容 |\n| --- | --- |\n| 表 | 表も表示できます |\n\n"
                  "-# 小さな注記の例です\n\n"
                  "文字数の設定を変えると、質問の最後に「（N文字で答えてください）」が付きます。")
        for i in range(0, len(answer), 40):
            if job.cancel.is_set():
                return
            job.out.put(("text", {"text": answer[: i + 40], "sources": [{k: v for k, v in x.items() if k in ("url", "site", "title", "cited")} for x in sources]}))
            time.sleep(0.25)
        job.out.put(("done", {"text": answer, "sources": sources}))

    def _scrape(self, job: Job, retry: bool = False):
        from playwright.sync_api import TimeoutError as PWTimeout

        hl = "ja" if job.lang == "ja" else "en"
        gl = "jp" if job.lang == "ja" else "us"
        url = f"https://www.google.com/search?udm=50&hl={hl}&gl={gl}&q={quote_plus(job.query)}"
        job.out.put(("status", "searching"))
        page = self.ctx.new_page()
        try:
            page.goto(url, wait_until="domcontentloaded")

            # 同意ダイアログ
            for label in ["すべて承認", "同意する", "Accept all", "I agree"]:
                try:
                    page.get_by_role("button", name=label).click(timeout=1200)
                    break
                except PWTimeout:
                    pass

            # CAPTCHA: ブラウザ画面で人が解くのを待つ
            if "/sorry/" in page.url:
                if self.mode != "normal":
                    # 画面外・画面なしではCAPTCHAを解けないので、このときだけ通常表示で開き直す
                    page.close()
                    self._launch("normal")
                    page = self.ctx.new_page()
                    page.goto(url, wait_until="domcontentloaded")
                job.out.put(("status", "captcha"))
                waited = 0
                while "/sorry/" in page.url and waited < CAPTCHA_WAIT_SEC:
                    if job.cancel.is_set():
                        return
                    time.sleep(1)
                    waited += 1
                if "/sorry/" in page.url:
                    job.out.put(("error", "CAPTCHAが解かれませんでした。"))
                    return
                job.out.put(("status", "searching"))

            # 回答のストリーミングが止まる(テキストが安定する)まで待つ
            last, changed_at, start, links, tick = "", time.time(), time.time(), [], 0
            while time.time() - start < MAX_WAIT_SEC:
                if job.cancel.is_set():
                    return
                try:
                    res = page.evaluate(EXTRACT_JS)
                except Exception:   # noqa: BLE001  (ページ遷移中など)
                    time.sleep(0.5)
                    continue
                if any(m in res["text"] for m in UNAVAILABLE_MARKERS):
                    job.out.put(("error", "Google AI モードがこのブラウザ/アカウントで利用できません。"
                                          "--headless を使っている場合は外して(通常表示で)試してください。"
                                          "通常のChromeでも google.com/ai が使えるか確認してください。"))
                    return
                text = pick_text(res, job.query)
                tick += 1
                if tick % 7 == 1:
                    log(f"取得中 url={page.url[:70]} innerText={len(res['text'])} md={len(res.get('md') or '')} 回答={len(text)}字")
                if not last and not text and time.time() - start > (
                        NO_TEXT_SEC if self.mode == "normal" else HIDDEN_NO_TEXT_SEC):
                    break
                if text != last:
                    last, changed_at, links = text, time.time(), res["links"]
                    if text:
                        job.out.put(("text", {"text": text, "sources": clean_links(links)}))
                else:
                    if res["links"]:
                        links = res["links"]   # 本文が同じでも、出典リンクは最新のものを使う
                    if len(last) >= 30 and time.time() - changed_at >= STABLE_SEC:
                        break
                time.sleep(0.7)

            if not last:
                saved = dump_debug(page)
                if self.mode != "normal" and not retry:
                    # 画面外/画面なしだと回答が出ない環境があるため、通常表示で一度だけやり直し、以降も通常表示にする
                    log("画面外/画面なしで回答が出ませんでした。通常表示で再試行し、以降は通常表示で動作します。")
                    CONFIG["mode"] = "normal"
                    page.close()
                    self._launch("normal")
                    return self._scrape(job, retry=True)
                job.out.put(("error", "回答を取得できませんでした。"
                                      + (" 取得時の画面を debug フォルダに保存しました(debug/fail.png)。" if saved else "")
                                      + " 一度 --show を付けて起動し、ブラウザに何が表示されるか確認してください。"))
                return
            job.out.put(("done", {"text": last, "sources": clean_links(links)}))
        finally:
            try:
                page.close()
            except Exception:   # noqa: BLE001
                pass
            if self.mode != CONFIG["mode"]:   # CAPTCHA用に出した画面を閉じ、元の設定に戻す
                self._launch(CONFIG["mode"])


# ════════════════════════════════════════════════════════
#  出典の補足情報 (タイトル・公開日) を各ページのメタ情報から取得
# ════════════════════════════════════════════════════════
UA = ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
      "(KHTML, like Gecko) Chrome/124.0 Safari/537.36")
DATE_KEYS = ["article:published_time", "og:article:published_time", "datepublished", "date",
             "pubdate", "publishdate", "publish_date", "dc.date.issued", "dc.date",
             "parsely-pub-date", "sailthru.date"]


def is_public_url(url: str) -> bool:
    """社内/ローカルのアドレスへアクセスしないための簡易チェック"""
    try:
        u = urlparse(url)
        if u.scheme not in ("http", "https") or not u.hostname:
            return False
        for info in socket.getaddrinfo(u.hostname, None):
            ip = ipaddress.ip_address(info[4][0])
            if ip.is_private or ip.is_loopback or ip.is_link_local or ip.is_reserved:
                return False
        return True
    except Exception:   # noqa: BLE001
        return False


def normalize_date(raw: str) -> str:
    raw = (raw or "").strip()
    if not raw:
        return ""
    if re.fullmatch(r"\d{4}-\d{2}-\d{2}", raw):   # 日付のみ → そのまま(画面側で日付だけ表示)
        return raw
    try:
        return datetime.fromisoformat(raw.replace("Z", "+00:00")).isoformat()
    except ValueError:
        pass
    m = re.search(r"(\d{4})[-/.年](\d{1,2})[-/.月](\d{1,2})", raw)
    return f"{m.group(1)}-{int(m.group(2)):02d}-{int(m.group(3)):02d}" if m else ""


def parse_meta(doc: str) -> dict:
    metas = {}
    for tag in re.findall(r"<meta\s[^>]*>", doc, re.I):
        attrs = {k.lower(): v.strip("\"'") for k, v in re.findall(r"([\w:.-]+)\s*=\s*(\"[^\"]*\"|'[^']*')", tag)}
        key = (attrs.get("property") or attrs.get("name") or attrs.get("itemprop") or "").lower()
        if key and "content" in attrs:
            metas.setdefault(key, attrs["content"])
    published = ""
    for k in DATE_KEYS:
        published = normalize_date(metas.get(k, ""))
        if published:
            break
    if not published:
        m = re.search(r'"datePublished"\s*:\s*"([^"]+)"', doc) or \
            re.search(r"<time[^>]+datetime=[\"']([^\"']+)", doc, re.I)
        published = normalize_date(m.group(1)) if m else ""
    title = metas.get("og:title", "") or metas.get("twitter:title", "")
    if not title:
        m = re.search(r"<title[^>]*>(.*?)</title>", doc, re.I | re.S)
        title = m.group(1) if m else ""
    clean = lambda x: htmllib.unescape(re.sub(r"\s+", " ", x or "")).strip()   # noqa: E731
    desc = clean(metas.get("og:description") or metas.get("twitter:description") or metas.get("description"))
    return {"title": clean(title), "published": published, "description": desc[:200],
            "site": clean(metas.get("og:site_name")),
            "image": htmllib.unescape(metas.get("og:image") or metas.get("twitter:image") or "").strip()}


NO_FETCH_HOSTS = ("x.com", "twitter.com")   # ログイン壁があり、タイトル等が取れないため取得しない


def fetch_meta(url: str) -> dict:
    try:
        host = (urlparse(url).hostname or "").lower()
        if any(host == h or host.endswith("." + h) for h in NO_FETCH_HOSTS):
            return {}
        if not is_public_url(url):
            return {}
        import requests
        r = requests.get(url, timeout=6, stream=True,
                         headers={"User-Agent": UA, "Accept-Language": "ja,en;q=0.8"})
        if "html" not in r.headers.get("content-type", "").lower():
            return {}
        raw = r.raw.read(400_000, decode_content=True)
        m = re.search(rb"charset=[\"']?([\w-]+)", raw[:4000], re.I)
        enc = (r.encoding if "charset" in r.headers.get("content-type", "").lower() else None) \
            or (m.group(1).decode() if m else "utf-8")
        try:
            doc = raw.decode(enc, errors="replace")
        except LookupError:
            doc = raw.decode("utf-8", errors="replace")
        meta = parse_meta(doc)
        if meta.get("image"):
            img = urljoin(r.url, meta["image"])
            meta["image"] = img if urlparse(img).scheme == "https" else ""   # https の画像だけ使う
        return meta
    except Exception:   # noqa: BLE001
        return {}


def strip_site_suffix(title: str, *names: str) -> str:
    """「記事名 - サイト名」の末尾のサイト名を取り除く(サイト名は別行で表示するため)"""
    for n in names:
        if n:
            t = re.sub(r"\s*[-|｜–—:]\s*" + re.escape(n) + r"\s*$", "", title)
            if t and t != title:
                return t.strip()
    return title


def enrich_sources(sources: list, timeout: float = 8.0) -> list:
    """各出典ページを並列で読み、タイトル・説明文・サムネイル・公開日を補う。間に合わなかったものはそのまま返す"""
    result = [dict(s) for s in sources]
    if CONFIG["mock"] or not result:
        return result
    pool = ThreadPoolExecutor(max_workers=6)
    futs = {pool.submit(fetch_meta, s["url"]): i for i, s in enumerate(result)}
    try:
        for f in as_completed(futs, timeout=timeout):
            meta, i = f.result(), futs[f]
            r = result[i]
            if meta.get("published"):
                r["published"] = meta["published"]
            if meta.get("description"):
                r["description"] = meta["description"]
            if meta.get("image"):
                r["image"] = meta["image"]
            if meta.get("site") and not r.get("site"):
                r["site"] = meta["site"]
            title = strip_site_suffix(meta.get("title", ""), r.get("site"), meta.get("site"))
            if len(title) >= 3 and "javascript" not in title.lower():
                r["title"] = title    # ページ自体のタイトルを優先(Googleの表示と同様に記事名を見せる)
    except FutTimeout:
        pass
    pool.shutdown(wait=False, cancel_futures=True)
    return result


worker: "BrowserWorker | None" = None


def build_query(q: str, prev: list, lang: str, chars: int = 0) -> str:
    """直前までの質問を文脈として先頭に添え、文字数指定があれば質問の最後に付け足す"""
    prev = [p.strip() for p in prev if p and p.strip()][-3:]
    ja = lang == "ja"
    head = ""
    if prev:
        ctx = " / ".join(prev)
        head = f"(これまでの質問: {ctx}) " if ja else f"(Earlier questions: {ctx}) "
    tail = ""
    if chars > 0:
        tail = f"（{chars}文字で答えてください）,参考文献は記さずに文章のみで回答してください。" if ja else f" (Answer in about {chars} characters.)"
    return head + q + tail


def sse(obj: dict) -> str:
    return f"data: {json.dumps(obj, ensure_ascii=False)}\n\n"


@app.post("/api/ask")
def ask():
    body = request.get_json(force=True, silent=True) or {}
    q = (body.get("query") or "").strip()
    if not q:
        return jsonify(error="query is empty"), 400
    lang = body.get("lang", "ja")
    try:
        chars = max(0, min(int(body.get("chars") or 0), 5000))
    except (TypeError, ValueError):
        chars = 0
    job = Job(build_query(q, body.get("prev") or [], lang, chars), lang)
    worker.submit(job)

    @stream_with_context
    def gen():
        try:
            while True:
                try:
                    kind, val = job.out.get(timeout=15)
                except queue.Empty:
                    yield ": ping\n\n"
                    continue
                if kind == "status":
                    yield sse({"status": val})
                elif kind == "text":
                    yield sse({"text": val["text"]})
                elif kind == "done":
                    yield sse({"done": True, "text": val["text"]})   # 回答文のみ返す
                    break
                else:
                    yield sse({"error": val})
                    break
        finally:
            job.cancel.set()   # 中断・切断されたらブラウザ側の待機もやめる

    return Response(gen(), mimetype="text/event-stream",
                    headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


# ════════════════════════════════════════════════════════
#  画面
# ════════════════════════════════════════════════════════
@app.get("/api/health")
def health():
    return jsonify(ok=True, mock=CONFIG["mock"])


@app.get("/")
def index():
    return send_from_directory(BASE_DIR, "index.html")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=4040)
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--hidden", action="store_true", help="取得用ブラウザを画面の外に配置する(既定)")
    g.add_argument("--show", action="store_true", help="取得用ブラウザを通常どおり画面に表示する")
    g.add_argument("--headless", action="store_true", help="完全に画面なし(試験的。AIモードが使えない場合があります)")
    ap.add_argument("--mock", action="store_true", help="Googleに接続せずダミー回答を返す(UI確認用)")
    args = ap.parse_args()
    CONFIG.update(mode="headless" if args.headless else "normal" if args.show else "hidden", mock=args.mock)
    worker = BrowserWorker()
    print(f"→ http://{args.host}:{args.port}")
    app.run(host=args.host, port=args.port, threaded=True)