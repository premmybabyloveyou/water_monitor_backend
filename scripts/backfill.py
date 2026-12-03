"""ดึงภาพ Sentinel-2 ย้อนหลังให้มากที่สุดเท่าที่มี (ตั้งแต่ 2017) ลงข้อมูลของหน้าเว็บ

ดึงทีละปีต่อพื้นที่ แล้วรวมกับข้อมูลเดิม (ของเดิมไม่หาย รันซ้ำได้)
ไม่สร้างภาพซ้อนแผนที่ทุกภาพ: หน้าเว็บจะสร้างให้เองตอนกดเลือกวันที่นั้น

รัน (จากโฟลเดอร์ backend):
    python -m scripts.backfill                       # ทุกพื้นที่ ตั้งแต่ภาพแรกที่มี
    python -m scripts.backfill --sites medical
    python -m scripts.backfill --start 2020-01-01
    python -m scripts.backfill --overlays            # สร้างภาพซ้อนให้ภาพล่าสุด MAX_AUTO_OVERLAYS ภาพด้วย
"""
import argparse
import logging
import time

from app import config, gee_client

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", default=gee_client.S2_SR_FIRST_DATE)
    ap.add_argument("--sites", nargs="+", default=list(config.SITES), choices=list(config.SITES))
    ap.add_argument("--overlays", action="store_true", help="สร้างภาพซ้อนอัตโนมัติด้วย (ช้าลง)")
    a = ap.parse_args()

    for slug in a.sites:
        site = config.get_site(slug)
        t = time.time()
        r = gee_client.refresh(site, start=a.start, auto_overlays=a.overlays)
        store = gee_client.load_store(site)
        scenes = store["scenes"]
        clear = [s for s in scenes if s["clear_frac"] >= config.MIN_CLEAR_FRAC]
        at_buoy = [s for s in scenes if s.get("buoy_has_data")]
        print(f"\n[{slug}] {site.name}  ({time.time() - t:.0f} วินาที)")
        print(f"  ภาพทั้งหมด {len(scenes)}  ตั้งแต่ {r['first']}")
        print(f"  ฟ้าโปร่งเหนือสระ >= {config.MIN_CLEAR_FRAC:.0%}: {len(clear)}")
        print(f"  มีค่าที่จุดทุ่น: {len(at_buoy)}")
    print("\nเสร็จแล้ว รีเฟรชหน้าเว็บได้เลย (ไม่ต้องรีสตาร์ท uvicorn)")


if __name__ == "__main__":
    main()
