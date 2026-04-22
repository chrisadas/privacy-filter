"""
PII detection test - English vs Thai
Model: openai/privacy-filter
"""
import io
import os
import sys
import torch
from transformers import pipeline

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

MODEL_PATH = os.path.join(os.path.dirname(__file__), "model")

# ── Test cases ────────────────────────────────────────────────────────────────

ENGLISH_CASES = [
    # --- with explicit cues ---
    ("[cue] Full name",       "My name is Jonathan Whitfield and I live in Seattle."),
    ("[cue] Email",           "You can reach me at jonathan.whitfield@gmail.com for questions."),
    ("[cue] Phone",           "Call me at +1 (206) 555-0173 anytime."),
    ("[cue] Address",         "I live at 4821 Pine Street, Apt 3B, Seattle, WA 98101."),
    ("[cue] Account number",  "My account number is 4539-1488-0343-6467."),
    ("[cue] Secret",          "The API key is sk-proj-A1B2C3D4E5F6G7H8I9J0K1L2M3N4O5P6Q7R8S9T0."),
    ("[cue] DOB",             "Date of birth: March 14, 1985."),
    ("[cue] Mixed dense", (
        "Hi, I'm Sarah Chen. My SSN is 123-45-6789, email is sarah.chen@outlook.com, "
        "phone (415) 867-5309, and I live at 900 Market St, San Francisco, CA 94102."
    )),
    # --- no explicit cues ---
    ("[no cue] Name in sentence",     "Jonathan Whitfield called this morning about the invoice."),
    ("[no cue] Name as signature",    "Thanks,\nSarah Chen\nSenior Account Manager"),
    ("[no cue] Phone bare",           "(206) 555-0173"),
    ("[no cue] Phone in context",     "Heard back yet? Try 415-867-5309 again, she usually picks up."),
    ("[no cue] Email bare",           "sarah.chen@outlook.com"),
    ("[no cue] Email in sentence",    "Forward everything to jonathan.whitfield@gmail.com before EOD."),
    ("[no cue] Address in sentence",  "The delivery went to 4821 Pine Street, Apt 3B, Seattle, WA 98101 yesterday."),
    ("[no cue] Card number bare",     "4539-1488-0343-6467"),
    ("[no cue] SSN bare",             "123-45-6789"),
    ("[no cue] Credential in config", "OPENAI_API_KEY=sk-proj-A1B2C3D4E5F6G7H8I9J0K1L2M3N4O5P6Q7R8S9T0"),
    ("[no cue] URL bare",             "https://sarahchen.dev/contact"),
    ("[no cue] Date bare",            "Born 14/03/1985, applied for a loan last Tuesday."),
    ("[no cue] Mixed natural chat", (
        "Hey, got your message. Sarah Chen is CC'd — "
        "loop her in at sarah.chen@outlook.com or just ring (415) 867-5309. "
        "Package should arrive at 900 Market St, San Francisco, CA 94102 by Thursday."
    )),
    ("[no cue] No PII",               "The quarterly numbers look strong across all regions."),
]

THAI_CASES = [
    # --- with explicit cues ---
    ("[cue] ชื่อ-นามสกุล",       "ผมชื่อ สมชาย ใจดี อาศัยอยู่ที่กรุงเทพมหานคร"),
    ("[cue] อีเมล",               "ติดต่อได้ที่ somchai.jaidee@gmail.com ครับ"),
    ("[cue] เบอร์โทรศัพท์",       "โทรหาได้ที่ 081-234-5678 หรือ +66 81 234 5678"),
    ("[cue] ที่อยู่",             "ที่อยู่: 123 ถนนสุขุมวิท แขวงคลองเตย เขตคลองเตย กรุงเทพมหานคร 10110"),
    ("[cue] เลขบัตรประชาชน",      "เลขบัตรประชาชน 3-1001-12345-67-8"),
    ("[cue] ผสม dense", (
        "สวัสดีครับ ผมชื่อ นายสมศักดิ์ วงศ์สวัสดิ์ เบอร์โทร 089-765-4321 "
        "อีเมล somsak.w@hotmail.com อยู่ที่ 55/2 ซอยลาดพร้าว 71 กรุงเทพฯ 10230"
    )),
    # --- no explicit cues ---
    ("[no cue] ชื่อในประโยค",     "สมชาย ใจดี โทรมาเมื่อเช้าเรื่องใบแจ้งหนี้"),
    ("[no cue] ชื่อในแชท",        "ฝากบอก นายสมศักดิ์ วงศ์สวัสดิ์ ด้วยนะครับ"),
    ("[no cue] เบอร์โทรเปล่า",    "081-234-5678"),
    ("[no cue] เบอร์ในประโยค",    "ลองโทรหา 089-765-4321 ดูนะ ปกติรับสายอยู่"),
    ("[no cue] อีเมลเปล่า",       "somsak.w@hotmail.com"),
    ("[no cue] อีเมลในประโยค",    "ส่งไฟล์ไปที่ somchai.jaidee@gmail.com ก่อนเที่ยงนะ"),
    ("[no cue] ที่อยู่ในประโยค",  "พัสดุจะส่งไปที่ 55/2 ซอยลาดพร้าว 71 กรุงเทพฯ 10230 ภายในพรุ่งนี้"),
    ("[no cue] เลขบัตรเปล่า",     "3-1001-12345-67-8"),
    ("[no cue] ผสม EN-TH", (
        "ชื่อ: Natthapong Srisuk, email: natthapong@company.co.th, "
        "เบอร์: +66-2-123-4567, ที่อยู่: 999 Rama IX Rd, Bangkok 10310"
    )),
    ("[no cue] แชทธรรมชาติ", (
        "อ้อ ลืมบอก สมชาย ใจดี ฝากเบอร์ไว้ 081-234-5678 "
        "บอกให้ส่งของไปที่ 123 ถนนสุขุมวิท แขวงคลองเตย กรุงเทพฯ 10110 ได้เลย"
    )),
    ("[no cue] ไม่มี PII",         "วันนี้อากาศดีมาก ท้องฟ้าสีฟ้าและแดดออก"),
]

# ── Helpers ───────────────────────────────────────────────────────────────────

LABEL_COLORS = {
    "private_person":  "\033[93m",  # yellow
    "private_email":   "\033[94m",  # blue
    "private_phone":   "\033[96m",  # cyan
    "private_address": "\033[92m",  # green
    "account_number":  "\033[91m",  # red
    "private_url":     "\033[95m",  # magenta
    "private_date":    "\033[33m",  # dark yellow
    "secret":          "\033[31m",  # dark red
}
RESET = "\033[0m"
BOLD  = "\033[1m"


def color_label(label: str) -> str:
    c = LABEL_COLORS.get(label, "\033[37m")
    return f"{c}{label}{RESET}"


def run_cases(classifier, cases: list[tuple[str, str]], section_title: str):
    print(f"\n{'='*70}")
    print(f"{BOLD}{section_title}{RESET}")
    print(f"{'='*70}")

    for description, text in cases:
        print(f"\n{BOLD}[{description}]{RESET}")
        print(f"  Input : {text}")

        entities = classifier(text)

        if not entities:
            print(f"  Result: {BOLD}(no PII detected){RESET}")
        else:
            print(f"  Result: {len(entities)} span(s) found")
            for ent in entities:
                label = ent["entity_group"]
                word  = ent["word"]
                score = ent["score"]
                start = ent["start"]
                end   = ent["end"]
                print(f"    • [{start:3d}:{end:3d}] {color_label(label):<30} \"{word}\"  (conf={score:.3f})")


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    print(f"{BOLD}Loading model from: {MODEL_PATH}{RESET}")
    print(f"CUDA available: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}")

    classifier = pipeline(
        task="token-classification",
        model=MODEL_PATH,
        device="cuda" if torch.cuda.is_available() else "cpu",
        dtype=torch.bfloat16,
        aggregation_strategy="simple",
    )

    run_cases(classifier, ENGLISH_CASES, "ENGLISH PII DETECTION")
    run_cases(classifier, THAI_CASES,    "THAI PII DETECTION")

    print(f"\n{'='*70}")
    print("Done.")


if __name__ == "__main__":
    main()
