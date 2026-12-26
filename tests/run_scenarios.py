"""
Menguji endpoint /ask pada aplikasi yang sedang berjalan (lokal maupun di dalam container).

Cara pakai (hanya butuh Python, tanpa library tambahan):
    python tests/run_scenarios.py
    python tests/run_scenarios.py --base-url http://localhost:8000

Skenario 1-5 adalah skenario wajib dari assignment brief, 6-9 adalah tambahan untuk
menguji kasus yang rawan salah arah. Hasil lengkap disimpan ke tests/hasil_pengujian.json.
"""

import argparse
import json
import sys
import time
import urllib.error
import urllib.request
from datetime import datetime
from pathlib import Path

# (nama, query, intent yang diharapkan, status yang diharapkan, teks yang wajib muncul di data)
SCENARIOS = [
    ("1. FAQ: kebijakan cuti", "Berapa jatah cuti saya?", "faq", "success", "12"),
    ("2. FAQ: reset password VPN", "Bagaimana cara reset password VPN?", "faq", "success", "portal"),
    ("3. Tiket ada di data", "Apa status tiket TICKET-0005 saya?", "ticket_status", "success", "Diproses"),
    ("4. Tiket tidak ada di data", "Apa status tiket TICKET-0042 saya?", "ticket_status", "success", "tidak ditemukan"),
    ("5. Di luar cakupan", "Rekomendasikan restoran enak di dekat kantor dong", "unknown", "error", "Maaf"),
    ("6. FAQ yang menyebut kata 'tiket'", "Kalau mau minta laptop baru, apakah harus buat tiket?", "faq", "success", "tiket"),
    ("7. FAQ yang tidak ada di knowledge base", "Apakah kantor menyediakan tempat parkir untuk karyawan?", "faq", "success", "tidak"),
    ("8. Cek tiket tanpa nomor", "Tiket saya sudah sampai mana ya?", "ticket_status", "error", "nomor tiket"),
    ("9. Query kosong", "   ", "unknown", "error", "tidak valid"),
]


def post_ask(base_url: str, query: str) -> tuple[int, dict]:
    request = urllib.request.Request(
        f"{base_url}/ask",
        data=json.dumps({"query": query}).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(request, timeout=120) as response:
            return response.status, json.load(response)
    except urllib.error.HTTPError as exc:
        return exc.code, json.load(exc)


def wait_until_ready(base_url: str, seconds: int = 120) -> None:
    deadline = time.time() + seconds
    while time.time() < deadline:
        try:
            with urllib.request.urlopen(f"{base_url}/health", timeout=5):
                return
        except OSError:
            time.sleep(2)
    sys.exit(f"Aplikasi tidak merespons di {base_url}. Pastikan aplikasi sudah berjalan.")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-url", default="http://localhost:8000")
    args = parser.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")

    wait_until_ready(args.base_url)

    records = []
    for name, query, intent, status, must_contain in SCENARIOS:
        http_status, body = post_ask(args.base_url, query)
        passed = (
            body.get("intent") == intent
            and body.get("status") == status
            and must_contain.lower() in body.get("data", "").lower()
        )
        records.append(
            {
                "skenario": name,
                "query": query,
                "intent_diharapkan": intent,
                "http_status": http_status,
                "response": body,
                "sesuai": passed,
            }
        )
        print(f"\n[{'SESUAI' if passed else 'TIDAK SESUAI'}] {name}")
        print(f"  Query    : {query}")
        print(f"  HTTP     : {http_status}")
        print(f"  Response : {json.dumps(body, ensure_ascii=False)}")

    total = sum(r["sesuai"] for r in records)
    print(f"\nHasil: {total}/{len(records)} skenario sesuai harapan")

    output = Path(__file__).with_name("hasil_pengujian.json")
    report = {"waktu": datetime.now().isoformat(timespec="seconds"), "hasil": records}
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Detail disimpan ke {output}")
    return 0 if total == len(records) else 1


if __name__ == "__main__":
    sys.exit(main())
