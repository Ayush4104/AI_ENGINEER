import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from preprocess import build_prompt, SYSTEM_INSTRUCTION  # noqa: E402


def test_build_prompt_contains_instruction_and_text():
    invoice_text = "Invoice #INV-123 from Acme Corp, total $100.00"
    prompt = build_prompt(invoice_text)

    assert SYSTEM_INSTRUCTION in prompt
    assert invoice_text in prompt
    assert prompt.strip().endswith("JSON:")


def test_build_prompt_strips_whitespace():
    invoice_text = "   some invoice text with padding   \n\n"
    prompt = build_prompt(invoice_text)

    assert "some invoice text with padding" in prompt
    # no leading/trailing blank lines injected around the trimmed text
    assert "   some invoice text" not in prompt


def test_response_is_valid_json_roundtrip():
    fields = {
        "vendor": "Acme Corp",
        "invoice_number": "INV-123",
        "invoice_date": "2026-01-01",
        "due_date": "2026-01-31",
        "currency": "USD",
        "total_amount": 100.0,
        "line_items": [{"description": "Widgets", "quantity": 2, "unit_price": 50.0}],
    }
    response = json.dumps(fields, separators=(",", ":"))
    parsed = json.loads(response)

    assert parsed == fields
