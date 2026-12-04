"""Synthetic decks (fictional AcmeBox product line) + a question file with known answers.

Everything here is invented. Used for development and tests only.
"""
from __future__ import annotations

import io
import json
import uuid
from pathlib import Path

from lxml import etree
from PIL import Image
from pptx import Presentation
from pptx.chart.data import CategoryChartData
from pptx.enum.chart import XL_CHART_TYPE
from pptx.util import Inches

P14 = "http://schemas.microsoft.com/office/powerpoint/2010/main"
P = "http://schemas.openxmlformats.org/presentationml/2006/main"
SMARTART_XML = (
    f'<p:graphicFrame xmlns:p="{P}" xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main">'
    '<p:nvGraphicFramePr><p:cNvPr id="99" name="SmartArt"/><p:cNvGraphicFramePr/><p:nvPr/></p:nvGraphicFramePr>'
    '<p:xfrm><a:off x="0" y="0"/><a:ext cx="100" cy="100"/></p:xfrm>'
    '<a:graphic><a:graphicData uri="http://schemas.openxmlformats.org/drawingml/2006/diagram"/></a:graphic>'
    "</p:graphicFrame>"
)


class DeckBuilder:
    def __init__(self, deck_id: str, title: str):
        self.deck_id, self.title = deck_id, title
        self.prs = Presentation()
        self.prs.core_properties.title = title

    def slide(self, title=None, bullets=None, table=None, merge_header=False, notes=None,
              hidden=False, group_text=None, chart=None, image=False, smartart=False) -> str:
        layout = 1 if bullets else 5 if title else 6
        s = self.prs.slides.add_slide(self.prs.slide_layouts[layout])
        if title and s.shapes.title is not None:
            s.shapes.title.text = title
        if bullets:
            tf = s.placeholders[1].text_frame
            for i, b in enumerate(bullets):
                lvl, txt = (b if isinstance(b, tuple) else (0, b))
                p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
                p.text, p.level = txt, lvl
        if table:
            rows, cols = len(table), len(table[0])
            t = s.shapes.add_table(rows, cols, Inches(0.5), Inches(2), Inches(9), Inches(0.4 * rows)).table
            for r, row in enumerate(table):
                for c, v in enumerate(row):
                    t.cell(r, c).text = v
            if merge_header:
                t.cell(0, 0).merge(t.cell(0, cols - 1))
        if group_text:
            g = s.shapes.add_group_shape()
            inner = g.shapes.add_textbox(Inches(1), Inches(2), Inches(6), Inches(1))
            inner.text_frame.text = group_text
        if chart:
            cd = CategoryChartData()
            cd.categories = chart["categories"]
            cd.add_series(chart["series"], chart["values"])
            gf = s.shapes.add_chart(XL_CHART_TYPE.COLUMN_CLUSTERED, Inches(1), Inches(2), Inches(6), Inches(3.5), cd)
            gf.chart.has_title = True
            gf.chart.chart_title.text_frame.text = chart["title"]
        if image:
            buf = io.BytesIO()
            Image.new("RGB", (64, 64), (200, 220, 240)).save(buf, "PNG")
            buf.seek(0)
            s.shapes.add_picture(buf, Inches(1), Inches(1), Inches(4), Inches(3))
        if smartart:
            s.shapes._spTree.append(etree.fromstring(SMARTART_XML))
        if notes:
            s.notes_slide.notes_text_frame.text = notes
        if hidden:
            s._element.set("show", "0")
        return f"{self.deck_id}#s{len(self.prs.slides):03d}"

    def save(self, path: Path, sections: list[tuple[str, list[int]]] | None = None) -> None:
        if sections:
            root = self.prs.part._element
            ids = [int(x.get("id")) for x in root.xpath('.//*[local-name()="sldIdLst"]/*[local-name()="sldId"]')]
            sec = "".join(
                f'<p14:section name="{n}" id="{{{str(uuid.uuid4()).upper()}}}"><p14:sldIdLst>'
                + "".join(f'<p14:sldId id="{ids[k - 1]}"/>' for k in nos)
                + "</p14:sldIdLst></p14:section>" for n, nos in sections)
            xml = (f'<p:extLst xmlns:p="{P}"><p:ext uri="{{521415D9-36F7-43E2-AB2F-B90AF26B5E84}}">'
                   f'<p14:sectionLst xmlns:p14="{P14}">{sec}</p14:sectionLst></p:ext></p:extLst>')
            for old in root.xpath('./*[local-name()="extLst"]'):
                root.remove(old)
            root.append(etree.fromstring(xml))
        self.prs.save(str(path))


def build(outdir: str | Path) -> dict:
    """Write 4 decks + questions.jsonl into outdir. Returns {'decks': [...], 'questions': [...]}."""
    out = Path(outdir)
    out.mkdir(parents=True, exist_ok=True)
    Q: list[dict] = []

    def q(cluster, question, cat, gold, slides, answerable=True, diff=1):
        Q.append(dict(question=question, category=cat, gold_answer=gold, gold_slides=slides,
                      answerable=answerable, difficulty=diff,
                      deck_cluster=cluster if isinstance(cluster, list) else [cluster]))

    # ---------------- AcmeBox Mini ----------------
    m = DeckBuilder("acmebox-mini", "AcmeBox Mini 產品簡介")
    m1 = m.slide("AcmeBox Mini 產品簡介", ["桌上型 NAS", "2 bay", "目標客群：小型辦公室"])
    m2 = m.slide("規格表", table=[["AcmeBox Mini 規格", ""], ["容量上限", "8 TB"], ["連接埠", "1 x 1GbE"],
                                   ["功耗", "18 W"], ["保固", "2 年"], ["預設管理埠", "8080"]], merge_header=True)
    m3 = m.slide("初始設定步驟", [
        "1. 接上電源與網路線", "2. 開機後等待 LED 變綠", "3. 瀏覽器開啟 http://acmebox.local:8080",
        "4. 建立管理員帳號", "5. 選擇 RAID 模式"],
        notes="客戶常忘記第 2 步，LED 閃橘燈代表仍在初始化，約需 3 分鐘")
    m4 = m.slide("內部定價備忘", ["經銷價 NT$ 7,200"], hidden=True)
    m5 = m.slide("備份功能", group_text="快照 snapshot 每日 02:00 自動執行", notes="快照最多保留 14 份")
    m6 = m.slide(image=True)
    m7 = m.slide("常見問題 FAQ", ["Q: 硬碟壞掉怎麼辦？", (1, "A: 熱抽換 hot-swap 後自動重建 rebuild")])
    m8 = m.slide("效能比較", chart=dict(title="AcmeBox Mini 循序讀取 MB/s", categories=["讀取", "寫入"],
                                     series="Mini", values=[112, 98]))
    m.save(out / "AcmeBox-Mini.pptx", sections=[("基本", [1, 2, 3]), ("進階", [4, 5, 6, 7, 8])])

    # ---------------- AcmeBox Pro ----------------
    p = DeckBuilder("acmebox-pro", "AcmeBox Pro 企業級儲存")
    p1 = p.slide("AcmeBox Pro 企業級儲存", ["企業級 NAS", "8 bay"])
    p2 = p.slide("規格表", table=[["項目", "數值"], ["容量上限", "96 TB"], ["連接埠", "2 x 10GbE"],
                                   ["功耗", "145 W"], ["保固", "5 年"], ["預設管理埠", "9443"]])
    p3 = p.slide("高可用 HA 設定", [
        "1. 準備兩台 Pro", "2. 以 heartbeat 線連接", "3. 在 Cluster 頁面啟用 HA",
        "4. 設定 virtual IP", "5. 測試 failover"], notes="failover 時間目標 30 秒以內")
    p4 = p.slide("快照政策", ["快照每小時執行"], notes="快照最多保留 72 份")
    p5 = p.slide("Roadmap 2027", ["Q2 2027 推出 AcmeBox Pro G2"], hidden=True)
    p6 = p.slide("支援的 RAID 模式", table=[["模式", "最少硬碟", "可容忍故障"], ["RAID 5", "3", "1"],
                                            ["RAID 6", "4", "2"], ["RAID 10", "4", "每組 1"]])
    p7 = p.slide(image=True)
    p8 = p.slide("支援流程", smartart=True)
    p.save(out / "AcmeBox-Pro.pptx")

    # ---------------- AcmeCam ----------------
    c = DeckBuilder("acmecam", "AcmeCam 網路攝影機")
    c1 = c.slide("AcmeCam 網路攝影機", ["4K 網路攝影機", "適用門口與倉庫"])
    c2 = c.slide("規格表", table=[["項目", "數值"], ["解析度", "3840x2160"], ["視角", "110°"],
                                   ["夜視距離", "15 m"], ["保固", "1 年"], ["供電", "PoE 802.3af"]])
    c3 = c.slide("安裝步驟", ["1. 以 PoE (802.3af) 網路線連接", "2. 下載 AcmeCam Viewer app",
                              "3. 掃描機身 QR code", "4. 設定錄影位置"])
    c4 = c.slide("錄影儲存", ["支援 microSD 最大 256 GB", "或透過 RTSP 寫入 AcmeBox NAS"],
                 notes="microSD 滿了之後會循環覆寫 (loop recording) 最舊的檔案")
    c5 = c.slide("供應商成本", ["鏡頭模組成本 US$ 11"], hidden=True)
    c6 = c.slide("告警與通知", ["人形偵測 person detection", "即時推播"], notes="推播延遲 < 3 秒")
    c7 = c.slide(image=True)
    c8 = c.slide("韌體更新", ["1. 開啟 Viewer app", "2. 設定 > 韌體 > 檢查更新", "3. 更新期間請勿斷電"])
    c.save(out / "AcmeCam.pptx")

    # ---------------- AcmeHub ----------------
    h = DeckBuilder("acmehub", "AcmeHub IoT 閘道器")
    h1 = h.slide("AcmeHub IoT 閘道器", ["家用與小型辦公室 IoT 閘道器"])
    h2 = h.slide("規格表", table=[["項目", "數值"], ["支援協定", "Zigbee 3.0, Z-Wave, BLE 5.0"],
                                   ["最大裝置數", "128"], ["功耗", "5 W"], ["保固", "3 年"]])
    h3 = h.slide("配對裝置流程", ["1. 長按 Pair 鍵 5 秒", "2. LED 藍燈閃爍", "3. App 選擇 Add device",
                                  "4. 於 60 秒內完成配對"])
    h4 = h.slide("重設 factory reset", ["長按 Reset 鍵 10 秒"], notes="重設成功時 LED 紅燈閃 3 次")
    h5 = h.slide("測試帳號", ["demo 帳號：demo / 僅供內部測試"], hidden=True)
    h6 = h.slide("與 AcmeBox 整合", ["AcmeHub 可將感測器記錄備份至 AcmeBox Mini 或 Pro 的 /iot-logs 共享資料夾"])
    h7 = h.slide(image=True)
    h8 = h.slide("系統需求", table=[["項目", "需求"], ["App", "iOS 16+ / Android 12+"], ["網路", "2.4 GHz Wi-Fi"]])
    h.save(out / "AcmeHub.pptx")

    MI, PR, CA, HU = "acmebox-mini", "acmebox-pro", "acmecam", "acmehub"
    S, T, M, ST, X, N, PA = ("single_slide", "table_numeric", "cross_slide", "procedure",
                             "cross_deck", "unanswerable", "paraphrase")
    # single-slide facts
    q(MI, "AcmeBox Mini 的快照最多保留幾份？", S, "14 份", [m5], diff=2)
    q(MI, "初始設定時 LED 閃橘燈代表什麼？", S, "仍在初始化，約需 3 分鐘", [m3], diff=2)
    q(MI, "AcmeBox Mini 有幾個 bay？", S, "2 bay", [m1])
    q(PR, "AcmeBox Pro 的快照多久執行一次？", S, "每小時", [p4])
    q(PR, "HA 的 failover 時間目標是多少？", S, "30 秒以內", [p3], diff=2)
    q(CA, "AcmeCam 推播通知的延遲上限是多少？", S, "< 3 秒", [c6], diff=2)
    q(CA, "microSD 滿了之後 AcmeCam 會怎麼處理？", S, "循環覆寫最舊的檔案", [c4], diff=2)
    q(HU, "AcmeHub factory reset 成功時 LED 會有什麼反應？", S, "紅燈閃 3 次", [h4], diff=2)
    q(HU, "AcmeHub 配對時要在多少秒內完成？", S, "60 秒", [h3])
    q(MI, "Hot-swap 硬碟之後系統會怎麼做？", S, "自動重建 rebuild", [m7])
    q(PR, "What is the planned release for AcmeBox Pro G2?", S, "Q2 2027", [p5], diff=2)
    q(MI, "AcmeBox Mini 適合什麼客群？", S, "小型辦公室", [m1])
    q(MI, "AcmeBox Mini 是什麼類型的產品？", S, "桌上型 NAS", [m1])
    q(PR, "AcmeBox Pro 有幾個 bay？", S, "8 bay", [p1])
    # table / numeric
    q(MI, "AcmeBox Mini 的循序寫入速度是多少 MB/s？", T, "98 MB/s", [m8])
    q(PR, "RAID 6 最少需要幾顆硬碟、可容忍幾顆故障？", T, "4 顆；2 顆", [p6], diff=2)
    q(HU, "AcmeHub 最大支援幾個裝置？", T, "128", [h2])
    q(CA, "AcmeCam 的視角是幾度？", T, "110°", [c2])
    q(MI, "AcmeBox Mini 的循序讀取速度是多少 MB/s？", T, "112 MB/s", [m8], diff=2)
    # cross-slide integration
    q(MI, "AcmeBox Mini 初始設定要連到哪個埠號？它是不是規格表上的預設管理埠？", M, "8080；是", [m2, m3], diff=2)
    q(PR, "Pro 設定 HA 的第幾步要設定 virtual IP？Pro 的預設管理埠是多少？", M, "第 4 步；9443", [p3, p2], diff=3)
    q(CA, "AcmeCam 用什麼方式供電安裝？錄影用 microSD 最大多大？", M, "PoE 802.3af；256 GB", [c3, c4], diff=2)
    q(HU, "AcmeHub 配對時 LED 是什麼狀態？factory reset 要長按幾秒？", M, "藍燈閃爍；10 秒", [h3, h4], diff=2)
    q(MI, "AcmeBox Mini 的快照保留份數是多少？硬碟損壞時如何處理？", M, "14 份；hot-swap 後自動重建", [m5, m7], diff=2)
    q(PR, "Pro 的快照頻率與保留份數是多少？RAID 6 可容忍幾顆硬碟故障？", M, "每小時、72 份；2 顆", [p4, p6], diff=3)
    q(HU, "AcmeHub 備份感測器記錄到 AcmeBox 的資料夾叫什麼？AcmeHub 功耗多少？", M, "/iot-logs；5 W", [h6, h2], diff=3)
    q(CA, "AcmeCam 的夜視距離與推播延遲各是多少？", M, "15 m；< 3 秒", [c2, c6], diff=2)
    # procedures
    q(MI, "請列出 AcmeBox Mini 初始設定的步驟。", ST, "接電源網路線→等 LED 變綠→開 8080 網址→建管理員→選 RAID", [m3], diff=2)
    q(PR, "AcmeBox Pro 的 HA 設定流程是什麼？", ST, "兩台 Pro→heartbeat 線→啟用 HA→設 virtual IP→測 failover", [p3], diff=2)
    q(CA, "AcmeCam 的安裝步驟是什麼？", ST, "PoE 網路線→下載 Viewer→掃 QR code→設定錄影位置", [c3], diff=2)
    q(HU, "AcmeHub 配對裝置的流程是什麼？", ST, "長按 Pair 5 秒→LED 藍燈閃→App Add device→60 秒內完成", [h3], diff=2)
    # cross-deck
    q([MI, PR], "Mini 與 Pro 的快照保留份數各是多少？", X, "Mini 14 份；Pro 72 份", [m5, p4], diff=2)
    q([MI, PR], "Mini 與 Pro 的預設管理埠分別是？", X, "8080；9443", [m2, p2], diff=2)
    q([MI, PR], "Mini 與 Pro 的功耗相差多少瓦？", X, "127 W（145 − 18）", [m2, p2], diff=3)
    q([CA, HU], "AcmeCam 與 AcmeHub 哪一個保固比較長？", X, "AcmeHub（3 年 vs 1 年）", [c2, h2], diff=2)
    # unanswerable
    q(MI, "AcmeBox Mini 支援 SSD 快取嗎？", N, "", [], answerable=False, diff=2)
    q(PR, "AcmeBox Pro 的經銷價是多少？", N, "", [], answerable=False, diff=3)
    q(CA, "AcmeCam 支援雙向語音通話嗎？", N, "", [], answerable=False, diff=2)
    q(HU, "AcmeHub 支援 Matter 協定嗎？", N, "", [], answerable=False, diff=2)
    # paraphrase / colloquial
    q(MI, "要是有顆碟掛掉了，Mini 要怎麼處理？", PA, "hot-swap 後自動重建", [m7], diff=2)
    q(HU, "想把家裡感測器的資料備份到 NAS，AcmeHub 可以放哪裡？", PA, "AcmeBox Mini 或 Pro 的 /iot-logs 共享資料夾", [h6], diff=2)

    for i, d in enumerate(Q):
        d["qid"] = f"q{i + 1:03d}"
        d["split"] = "dev" if i % 4 == 0 else "test"
        d["gold_source"] = "human"
        d["notes"] = "synthetic"
    with open(out / "questions.jsonl", "w", encoding="utf-8") as f:
        for d in Q:
            f.write(json.dumps(d, ensure_ascii=False) + "\n")
    return {"decks": sorted(out.glob("*.pptx")), "questions": Q}
