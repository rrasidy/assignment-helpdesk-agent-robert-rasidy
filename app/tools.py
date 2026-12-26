"""
Modul Tools: fungsi "aksi" yang dipanggil router ketika user meminta data spesifik.

Status tiket dicari dengan pencocokan ID yang persis, bukan retrieval semantik, karena
embedding TICKET-0004 dan TICKET-0005 hampir sama padahal datanya sama sekali berbeda.
"""

import logging
from pathlib import Path

import pandas as pd

logger = logging.getLogger("helpdesk.tools")

MOCK_TICKETS_PATH = Path(__file__).resolve().parent.parent / "data" / "mock_tickets.csv"


def get_ticket_status(ticket_id: str) -> str:
    """
    Mencari status tiket berdasarkan ticket_id pada mock_tickets.csv.
    Selalu mengembalikan pesan yang bisa dibaca user, tidak pernah melempar exception.
    """
    ticket_id = str(ticket_id or "").strip().upper()
    if not ticket_id:
        return "Nomor tiket belum disebutkan. Mohon sertakan nomor tiket, contoh: TICKET-0005."

    try:
        # Dibaca setiap kali dipanggil supaya selalu memakai data tiket terbaru.
        tickets = pd.read_csv(MOCK_TICKETS_PATH, dtype=str).fillna("-")
        match = tickets[tickets["ticket_id"].str.strip().str.upper() == ticket_id]
    except (OSError, ValueError, KeyError) as exc:
        logger.error("Data tiket gagal dibaca: %s", exc)
        return "Data tiket sedang tidak dapat diakses. Silakan coba beberapa saat lagi."

    if match.empty:
        return (
            f"Tiket {ticket_id} tidak ditemukan. "
            "Mohon periksa kembali nomor tiket Anda atau hubungi tim IT Support."
        )

    ticket = match.iloc[0]
    # employee_name sengaja tidak ditampilkan: API ini belum memiliki autentikasi.
    return (
        f"Tiket {ticket_id} ({ticket['subject']}) berstatus: {ticket['status']}. "
        f"Pembaruan terakhir: {ticket['last_update']}."
    )
