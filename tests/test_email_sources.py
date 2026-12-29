"""Invoices that arrive by email: an .eml dropped on Mimic, and an IMAP inbox (Gmail)."""

import imaplib
from email.message import EmailMessage

from fastapi.testclient import TestClient

from mimic import mailbox
from mimic.mailbox import fetch_imap, invoices_from_mail
from mimic.server import create_app


def _mail(subject="Invoice INV-7", body="Please find our invoice attached.", pdf=True) -> bytes:
    msg = EmailMessage()
    msg["From"] = "Hydro Services <billing@hydro.example>"
    msg["Subject"] = subject
    msg.set_content(body)
    if pdf:
        msg.add_attachment(b"%PDF-1.4 fake", maintype="application", subtype="pdf",
                           filename="INV-7.pdf")  # fmt: skip
        msg.add_attachment(
            b"\x89PNG small logo", maintype="image", subtype="png", filename="logo.png"
        )
    return bytes(msg)


def test_the_invoice_attachment_is_kept_not_the_logo(tmp_path):
    path = tmp_path / "mail.eml"
    path.write_bytes(_mail())
    assert invoices_from_mail(path, tmp_path / "out") == ["mail-INV-7.pdf"]


def test_an_invoice_written_in_the_body_is_kept_as_text(tmp_path):
    path = tmp_path / "mail.eml"
    path.write_bytes(_mail(body="Invoice INV-8, total due $120.00", pdf=False))
    saved = invoices_from_mail(path, tmp_path / "out")
    assert saved == ["mail.txt"]
    assert "total due $120.00" in (tmp_path / "out" / "mail.txt").read_text()


def test_emails_dropped_on_the_page_give_their_invoice(tmp_path):
    client = TestClient(create_app())
    r = client.post(
        "/api/upload", files=[("files", ("from-outlook.eml", _mail(), "message/rfc822"))]
    )
    assert r.status_code == 200
    assert r.json()["saved"] == ["from-outlook-INV-7.pdf"]


class FakeImap:
    """Two emails in the inbox: an invoice and a newsletter."""

    mails = {b"1": _mail(), b"2": _mail("Our December news", "Nothing to pay here", pdf=False)}
    seen: list = []

    def __init__(self, host):
        self.host = host

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def login(self, user, password):
        if password != "app-password":
            raise imaplib.IMAP4.error("[AUTHENTICATIONFAILED] Invalid credentials")

    def select(self, folder, readonly=False):
        assert readonly  # never changes the inbox
        return "OK", [b"2"]

    def search(self, charset, *criteria):
        return "OK", [b"1 2"]

    def fetch(self, msg_id, what):
        assert "PEEK" in what  # reading does not mark as read
        return "OK", [(b"1 (BODY[] {100}", self.mails[msg_id]), b")"]


def test_the_inbox_is_read_only_and_keeps_invoices_only(tmp_path, monkeypatch):
    monkeypatch.setattr(imaplib, "IMAP4_SSL", FakeImap)
    saved, looked = fetch_imap("imap.gmail.com", "me@gmail.com", "app-password", tmp_path)
    assert looked == 2 and saved == ["mail-1-INV-7.pdf"]


def test_a_wrong_password_is_explained(monkeypatch):
    monkeypatch.setattr(imaplib, "IMAP4_SSL", FakeImap)
    client = TestClient(create_app())
    r = client.post("/api/inbox/imap", json={"user": "me@gmail.com", "password": "wrong"})
    assert r.status_code == 400 and "app password" in r.json()["detail"]


def test_mail_types_are_known():
    assert {".eml", ".msg"} == mailbox.MAIL_TYPES
